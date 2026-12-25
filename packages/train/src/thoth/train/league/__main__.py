"""Run the self-play league, or look at it.

`make league` runs the league that packages/train/config/league.toml describes from
start to end: first its warm-up (imitation, then training against the bots), if
it isn't made yet, then the league's generations until `generations` are done
(0: forever). It resumes where it stopped. After every generation it rewrites
training/leagues/<name>/deploy/ (each side's pick, pick.txt) and report/ (the
progress plots, and summary.txt: the verdict and the standings). The other
targets act on the same league:

    make league                    # the warm-up if it isn't made, then the league
    make warmup                    # only the warm-up (to make it here and copy it to the training machine)
    make league-status             # its players and ratings, best first
    make league-best               # each side's deployment pick to training/leagues/<name>/deploy/
    make league-report             # the progress plots as PNGs in training/leagues/<name>/report/
    make league ARGS="--envs 2"    # a flag for this run only, over the file's

The league logs to training/leagues/<name>/league.log and keeps a copy of the
file it started with there (league.toml).
"""

import argparse
import logging
import shutil
from dataclasses import replace
from pathlib import Path

from thoth.core.config_arguments import parseWithConfig
from thoth.core.config_options import addOptions, optionsOf
from thoth.core.game import Game
from thoth.core.seats import populations, rivalOf
from thoth.core.side import Side
from thoth.train import paths
from thoth.train.auxiliary_config import AuxiliaryConfig
from thoth.train.console import logToConsole, logToFile
from thoth.train.curriculum.curriculum import Curriculum
from thoth.train.curriculum.progress import warmupProgress
from thoth.train.curriculum.warm_up import warmUp
from thoth.train.curriculum.warm_up_side import WarmUpSide
from thoth.train.game_option import addGameOption, gameOf
from thoth.train.imitate_config import ImitateConfig
from thoth.train.league.deployment import export
from thoth.train.league.diagnostics import diagnose, runsReport
from thoth.train.league.league import League
from thoth.train.league.league_config import LeagueConfig
from thoth.train.league.league_side import LeagueSide
from thoth.train.league.progress import summary
from thoth.train.league.progress_plots import writeReport
from thoth.train.league.registry import Registry
from thoth.train.league.standings import standings
from thoth.train.network_options import actorAuxiliaryOf, addNetworkOptions, networkSpecOf
from thoth.train.ppo_config import PPOConfig
from thoth.train.ppo_schedule import PPOSchedule
from thoth.train.reward_tables import addRewardOptions, rewardsOf
from thoth.train.side_options import addSideOptions, sideOptionsOf
from thoth.train.side_roles import SideRoles

log = logging.getLogger(__name__)

SIDE_TABLES = (
    PPOConfig,
    PPOSchedule,
    AuxiliaryConfig,
    ImitateConfig,
)  # each side's tables of settings (side_options.py)


def main(argv: list[str] | None = None) -> None:
    logToConsole()
    game = gameOf(argv, __doc__)
    parser = commandParser(game)
    args = parseWithConfig(parser, argv)
    config = leagueConfigOf(game, args, parser)
    if any((args.status, args.best, args.report, args.diagnose)):  # a look at the league, not a run
        look(game, config, args)
        return
    # the warm-up makes the base networks of the populations that don't name one
    networks = {
        side: warmUpSide(config.side(side), args, side) for side in populations(game) if not baseGiven(args, side)
    }
    if args.warm_up:
        if args.curriculum is None:
            parser.error("--warm-up makes the warm-up that --curriculum names")
        with logToFile(paths.CURRICULA / args.curriculum / "warm-up.log"):  # a warm-up alone keeps its log too
            warmUp(game, args.curriculum, networks, config.pools, config.seed)
        return
    runLeague(game, config, args, networks)


def commandParser(game: Game) -> argparse.ArgumentParser:
    """The league command's options: what to do, the league's settings, the
    game's rewards, and a table per side the game declares (its pool,
    benchmark, budgets and base network, its rewards, PPO and auxiliary step
    settings, and its warm-up's: what it copies and the new network): every
    population's (core/seats.py), so a symmetric game's league has one table,
    its first seat's."""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    addGameOption(p)
    p.add_argument(
        "--generations", type=int, default=0, help="the league's length: it stops once this many are done (0: never)"
    )
    p.add_argument("--status", action="store_true", help="print the standings and exit")
    p.add_argument(
        "--best",
        action="store_true",
        help="copy each side's deployment pick to training/leagues/<name>/deploy/ (<side>.pt, pick.txt) and exit",
    )
    p.add_argument(
        "--report", action="store_true", help="write the progress plots to training/leagues/<name>/report/ and exit"
    )
    p.add_argument(
        "--diagnose",
        action="store_true",
        help="diagnose every finished training run (each once), write training/leagues/<name>/report/runs.txt and exit",
    )
    p.add_argument("--warm-up", action="store_true", help="make the warm-up (--curriculum) and exit")
    p.add_argument(
        "--curriculum",
        default=None,
        help="the warm-up (training/curricula/<name>/), made first if it isn't: its networks are the base "
        "networks of the sides that don't name one (--<side>-base)",
    )
    addOptions(p, LeagueConfig)
    addRewardOptions(p, game)
    for side in populations(game):
        rival = rivalOf(game, side).value
        addOptions(p, LeagueSide, prefix=side.value, side=side.value, opponent=rival)
        addOptions(p, SideRoles, prefix=side.value, side=side.value, opponent=rival)
        for table in SIDE_TABLES:
            addSideOptions(p, table, side)
        addNetworkOptions(p, f"the warm-up's new {side.value} player's", prefix=side.value)
    return p


def leagueConfigOf(game: Game, args: argparse.Namespace, parser: argparse.ArgumentParser) -> LeagueConfig:
    """The league the options describe; with --curriculum, each side's base
    network is the warm-up's, unless the side names its own (`base`: an earlier
    league's pick, taken as it is)."""
    sides = {side.value: sideOf(game, args, side) for side in populations(game)}
    if args.curriculum is not None:
        if all(baseGiven(args, side) for side in populations(game)):
            parser.error("--curriculum makes the base networks of the sides without one, and every side names one")
        sides = {
            side.value: replace(sides[side.value], base=str(Curriculum.resultOf(args.curriculum, side)))
            if not baseGiven(args, side)
            else sides[side.value]
            for side in populations(game)
        }
    return LeagueConfig(sides=sides, **optionsOf(LeagueConfig, args))


def baseGiven(args: argparse.Namespace, side: Side) -> bool:
    """Whether the side names its base network itself (--<side>-base)."""
    return LeagueSide(**optionsOf(LeagueSide, args, prefix=side.value)).base is not None


def warmUpSide(table: LeagueSide, args: argparse.Namespace, side: Side) -> WarmUpSide:
    """What the side's warm-up makes: a new network of its actor's and critic's
    shape, copying its teacher, with its auxiliary step's settings and rewards."""
    return WarmUpSide(networkSpecOf(args, side.value), table.imitate, table.auxiliary, table.rewards)


def sideOf(game: Game, args: argparse.Namespace, side: Side) -> LeagueSide:
    """The side's table, from its options (--<side>-...); its actor's `auxiliary`
    applies to its base network too (the base's other shape values are its own)."""
    return LeagueSide(
        roles=SideRoles(**optionsOf(SideRoles, args, prefix=side.value)),
        rewards=rewardsOf(game, args, side),
        ppo=sideOptionsOf(PPOConfig, args, side),
        schedule=sideOptionsOf(PPOSchedule, args, side),
        imitate=sideOptionsOf(ImitateConfig, args, side),
        auxiliary=sideOptionsOf(AuxiliaryConfig, args, side),
        heads=actorAuxiliaryOf(args, side.value),
        **optionsOf(LeagueSide, args, prefix=side.value),
    )


def runLeague(game: Game, config: LeagueConfig, args: argparse.Namespace, networks: dict[Side, WarmUpSide]) -> None:
    """The warm-up if --curriculum names one, then the league's generations,
    logged to its folder."""
    with logToFile(config.folder / "league.log"):
        try:
            if args.curriculum is not None:
                warmUp(game, args.curriculum, networks, config.pools, config.seed)
            if args.config is not None:
                keepConfig(args.config, config.folder)
            runGenerations(game, config, args.generations)
            log.info(
                f"league {config.name}: {args.generations} generations done; its pick is in "
                f"{config.deployFolder}, its report in {config.reportFolder}"
            )
        except Exception:
            log.exception(f"league {config.name} stopped")
            raise


def runGenerations(game: Game, config: LeagueConfig, generations: int) -> None:
    """The generations the league still lacks of `generations` (0: forever)."""
    with Registry(paths.registryPath(config.folder)) as registry:
        left = remaining(registry, generations)
        if left is not None:
            League(config, registry, game).run(left)


def remaining(registry: Registry, generations: int) -> int | None:
    """How many generations League.run still has to run for the league to have
    `generations` (0: forever); None once it has them all."""
    if generations == 0:
        return 0
    left = generations - len(registry.generations.all(finishedOnly=True))
    return left if left > 0 else None


def look(game: Game, config: LeagueConfig, args: argparse.Namespace) -> None:
    """Print the league's standings, deployment pick, report or runs' diagnoses, as `args` asks."""
    if not paths.registryPath(config.folder).exists():
        print(notStarted(config.name, populations(game)))  # a look must not create the league
        return
    with Registry(paths.registryPath(config.folder)) as registry:
        if args.status:
            print(standings(registry, populations(game)))
        elif args.best:
            print(export(registry, populations(game), config.deployFolder))
        elif args.diagnose:
            report = runsReport(diagnose(registry, config.envs))
            (config.reportFolder / "runs.txt").parent.mkdir(parents=True, exist_ok=True)
            (config.reportFolder / "runs.txt").write_text(report + "\n")
            print(report)
        else:
            for path in writeReport(game, registry, config.folder / "report"):
                print(path)
            print(summary(game, registry))


def keepConfig(file: Path, folder: Path) -> None:
    """A copy of the config file the league started with, in its folder."""
    kept = folder / "league.toml"
    if not kept.exists():
        folder.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(file, kept)


def notStarted(name: str, sides: tuple[Side, ...]) -> str:
    """What the status shows before league `name` has records: the warm-ups' progress."""
    lines = [f"league {name} hasn't started: no records yet (a league starts once its warm-up is done)"]
    return "\n".join(lines + (warmupProgress(sides) or ["no warm-ups on this machine"]))


if __name__ == "__main__":
    main()
