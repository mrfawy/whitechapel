"""Run the self-play league, or look at it.

`make league GAME=<game>` runs the league that research/<game>/league.toml describes from
start to end: its generations until it stalls (its verdict, in report/summary.txt;
or with `generations`, that many), every side starting from its base (`[<side>] base`: a checkpoint, or "new"). It
resumes where it stopped. After every generation it rewrites
training/leagues/<name>/deploy/ (each side's pick, pick.txt) and report/ (the
progress plots, and summary.txt: the verdict and the standings). The other
targets act on the same league:

    make league GAME=<game>                    # the league, from its bases or where it stopped
    make league-status GAME=<game>             # its players and ratings, best first
    make league-best GAME=<game>               # each side's deployment pick to training/leagues/<name>/deploy/
    make league-report GAME=<game>             # the progress plots as PNGs in training/leagues/<name>/report/
    make league GAME=<game> ARGS="--envs 2"    # a flag for this run only, over the file's
    make league CONFIG=<file>                  # another file's league

The league logs to training/leagues/<name>/league.log and keeps a copy of the
file it started with there (league.toml).
"""

import argparse
import logging
import shutil
from pathlib import Path

from thoth.core.config_arguments import parseWithConfig
from thoth.core.config_options import addOptions, optionsOf
from thoth.core.game import Game
from thoth.core.seats import populations, rivalOf
from thoth.core.side import Side
from thoth.train import paths
from thoth.train.auxiliary_config import AuxiliaryConfig
from thoth.train.console import logToConsole, logToFile
from thoth.train.game_option import addGameOption, gameOf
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

SIDE_TABLES = (PPOConfig, PPOSchedule, AuxiliaryConfig)  # each side's tables of settings (side_options.py)


def main(argv: list[str] | None = None) -> None:
    logToConsole()
    game = gameOf(argv, __doc__)
    parser = commandParser(game)
    args = parseWithConfig(parser, argv)
    config = leagueConfigOf(game, args)
    if any((args.status, args.best, args.report, args.diagnose)):  # a look at the league, not a run
        look(game, config, args)
        return
    checkBases(game, config)
    runLeague(game, config, args)


def commandParser(game: Game) -> argparse.ArgumentParser:
    """The league command's options: what to do, the league's settings, the
    game's rewards, and a table per side the game declares (its pool,
    benchmark, budgets and base, its rewards, PPO and auxiliary step settings,
    and its networks' shape: a new base's, or the base's heads): every
    population's (core/seats.py), so a symmetric game's league has one table,
    its first seat's."""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    addGameOption(p)
    p.add_argument(
        "--generations",
        type=int,
        default=0,
        help="a set length: the league stops once this many are done (0: once it stalls)",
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
    addOptions(p, LeagueConfig)
    addRewardOptions(p, game)
    for side in populations(game):
        rival = rivalOf(game, side).value
        addOptions(p, LeagueSide, prefix=side.value, side=side.value, opponent=rival)
        addOptions(p, SideRoles, prefix=side.value, side=side.value, opponent=rival)
        for table in SIDE_TABLES:
            addSideOptions(p, table, side)
        addNetworkOptions(p, f"a new {side.value} base's", prefix=side.value)
    return p


def leagueConfigOf(game: Game, args: argparse.Namespace) -> LeagueConfig:
    """The league the options describe: its settings and a table per population."""
    sides = {side.value: sideOf(game, args, side) for side in populations(game)}
    return LeagueConfig(sides=sides, **optionsOf(LeagueConfig, args))


def checkBases(game: Game, config: LeagueConfig) -> None:
    """Every population names its base (LeagueConfig.base): a league without one
    is refused here, before its folder is made."""
    for side in populations(game):
        config.base(side)


def sideOf(game: Game, args: argparse.Namespace, side: Side) -> LeagueSide:
    """The side's table, from its options (--<side>-...): its actor's and critic's
    shape is a new base's; of a checkpoint's, only the actor's `auxiliary` applies
    (the base's other shape values are its own)."""
    return LeagueSide(
        roles=SideRoles(**optionsOf(SideRoles, args, prefix=side.value)),
        rewards=rewardsOf(game, args, side),
        ppo=sideOptionsOf(PPOConfig, args, side),
        schedule=sideOptionsOf(PPOSchedule, args, side),
        auxiliary=sideOptionsOf(AuxiliaryConfig, args, side),
        network=networkSpecOf(args, side.value),
        heads=actorAuxiliaryOf(args, side.value),
        **optionsOf(LeagueSide, args, prefix=side.value),
    )


def runLeague(game: Game, config: LeagueConfig, args: argparse.Namespace) -> None:
    """The league's generations, logged to its folder."""
    with logToFile(config.folder / "league.log"):
        try:
            if args.config is not None:
                keepConfig(args.config, config.folder)
            runGenerations(game, config, args.generations)
            where = f"its pick is in {config.deployFolder}, its report in {config.reportFolder}"
            log.info(f"league {config.name} ended; {where}")
        except Exception:
            log.exception(f"league {config.name} stopped")
            raise


def runGenerations(game: Game, config: LeagueConfig, generations: int) -> None:
    """The generations the league still lacks of `generations` (0: until it stalls)."""
    with Registry(paths.registryPath(config.folder)) as registry:
        left = remaining(registry, generations)
        if left is not None:
            League(config, registry, game).run(left)


def remaining(registry: Registry, generations: int) -> int | None:
    """How many generations League.run still has to run for the league to have
    `generations` (0: as many as it takes to stall); None once it has them all."""
    if generations == 0:
        return 0
    left = generations - len(registry.generations.all(finishedOnly=True))
    return left if left > 0 else None


def look(game: Game, config: LeagueConfig, args: argparse.Namespace) -> None:
    """Print the league's standings, deployment pick, report or runs' diagnoses, as `args` asks."""
    if not paths.registryPath(config.folder).exists():
        print(notStarted(config.name))  # a look must not create the league
        return
    with Registry(paths.registryPath(config.folder)) as registry:
        if args.status:
            print(standings(registry, populations(game), config.worstCaseGames))
        elif args.best:
            print(export(registry, populations(game), config.deployFolder, config.worstCaseGames))
        elif args.diagnose:
            report = runsReport(diagnose(registry, config.envs))
            (config.reportFolder / "runs.txt").parent.mkdir(parents=True, exist_ok=True)
            (config.reportFolder / "runs.txt").write_text(report + "\n")
            print(report)
        else:
            for path in writeReport(game, registry, config.folder / "report", config.worstCaseGames):
                print(path)
            print(summary(game, registry))


def keepConfig(file: Path, folder: Path) -> None:
    """A copy of the config file the league started with, in its folder."""
    kept = folder / "league.toml"
    if not kept.exists():
        folder.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(file, kept)


def notStarted(name: str) -> str:
    """What a look shows before league `name` has records."""
    return f"league {name} hasn't started: no records yet"


if __name__ == "__main__":
    main()
