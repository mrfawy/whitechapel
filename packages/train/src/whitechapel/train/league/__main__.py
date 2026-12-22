"""Run the self-play league (doc/rl-review.md R6.3), or look at it.

`make league` runs the league that packages/train/config/league.toml describes from
start to end: first its warm-up (imitation), if
it isn't made yet, then the league's generations until `generations` are done
(0: forever). It resumes where it stopped. After every generation it rewrites
training/leagues/<name>/deploy/ (each population's pick, pick.txt) and report/ (the
progress plots, and summary.txt: the verdict and the standings). The other
targets act on the same league:

    make league                    # the warm-up if it isn't made, then the league
    make warmup                    # only the warm-up (to make it here and copy it to the training machine)
    make league-status             # its players and ratings, best first
    make league-best               # each population's deployment pick to training/leagues/<name>/deploy/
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

from whitechapel.agents.networks import NetworkSpec
from whitechapel.core.config_arguments import parseWithConfig
from whitechapel.core.config_options import addOptions, optionsOf
from whitechapel.core.game import Game
from whitechapel.core.population import Population, populationsOf
from whitechapel.train import paths
from whitechapel.train.console import logToConsole, logToFile
from whitechapel.train.curriculum.curriculum import Curriculum
from whitechapel.train.curriculum.progress import warmupProgress
from whitechapel.train.curriculum.warm_up import curricula, warmUp
from whitechapel.train.game_option import addGameOption, gameOf
from whitechapel.train.league.deployment import export
from whitechapel.train.league.diagnostics import diagnose, runsReport
from whitechapel.train.league.league import League
from whitechapel.train.league.league_config import LeagueConfig
from whitechapel.train.league.league_population import LeaguePopulation
from whitechapel.train.league.progress import summary
from whitechapel.train.league.progress_plots import writeReport
from whitechapel.train.league.registry import Registry
from whitechapel.train.league.standings import standings
from whitechapel.train.network_options import addNetworkOptions, networkSpecOf
from whitechapel.train.population_prefix import flagPrefix
from whitechapel.train.population_roles import PopulationRoles
from whitechapel.train.ppo_options import addPopulationPpoOptions, populationPpoOf

log = logging.getLogger(__name__)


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
        players: networkSpecOf(args, flagPrefix(players))
        for players in populationsOf(game)
        if not baseGiven(args, players)
    }
    if args.warm_up or args.warm_up_round or args.warm_up_finish:
        if args.curriculum is None:
            parser.error("the warm-up is the one --curriculum names")
        with logToFile(paths.CURRICULA / args.curriculum / "warm-up.log"):  # a warm-up alone keeps its log too
            warmUpStep(game, config, args, networks)
        return
    runLeague(game, config, args, networks)


def commandParser(game: Game) -> argparse.ArgumentParser:
    """The league command's options: what to do, the league's settings, and a
    table per population of the game (its roles, budgets, base network, PPO
    settings and the warm-up's new network)."""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    addGameOption(p)
    p.add_argument(
        "--generations", type=int, default=0, help="the league's length: it stops once this many are done (0: never)"
    )
    p.add_argument("--status", action="store_true", help="print the standings and exit")
    p.add_argument(
        "--best",
        action="store_true",
        help="copy each population's deployment pick to training/leagues/<name>/deploy/ (<population>.pt, "
        "pick.txt) and exit",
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
        "--warm-up-round",
        action="store_true",
        help="run the warm-up's next round (--curriculum) for each population still warming up, save it and exit",
    )
    p.add_argument(
        "--warm-up-finish",
        action="store_true",
        help="finish the warm-up (--curriculum) from its last round: each population's network and verdict; exit",
    )
    p.add_argument(
        "--curriculum",
        default=None,
        help="the warm-up (training/curricula/<name>/), made first if it isn't: its networks are the base "
        "networks of the populations that don't name one (base in their table)",
    )
    addOptions(p, LeagueConfig)
    for players in populationsOf(game):
        prefix, opponents = flagPrefix(players), players.opponents(game).name
        addOptions(p, LeaguePopulation, prefix=prefix, population=players.name, opponent=opponents)
        addOptions(p, PopulationRoles, prefix=prefix, population=players.name, opponent=opponents)
        addPopulationPpoOptions(p, players)
        addNetworkOptions(p, f"the warm-up's new {players.name} player's", prefix=flagPrefix(players))
    return p


def leagueConfigOf(game: Game, args: argparse.Namespace, parser: argparse.ArgumentParser) -> LeagueConfig:
    """The league the options describe; with --curriculum, each population's base
    network is the warm-up's, unless the population names its own (`base`: an
    earlier league's pick, taken as it is)."""
    every = populationsOf(game)
    tables = {players.name: tableOf(args, players) for players in every}
    if args.curriculum is not None:
        if all(baseGiven(args, players) for players in every):
            parser.error("--curriculum makes the base networks of the populations without one, and each names one")
        tables = {
            players.name: tables[players.name]
            if baseGiven(args, players)
            else replace(tables[players.name], base=str(Curriculum.resultOf(args.curriculum, players)))
            for players in every
        }
    return LeagueConfig(populations=tables, **optionsOf(LeagueConfig, args))


def baseGiven(args: argparse.Namespace, players: Population) -> bool:
    """Whether the population names its base network itself (base in its table)."""
    return tableOf(args, players).base is not None


def tableOf(args: argparse.Namespace, players: Population) -> LeaguePopulation:
    """The population's table, from its options (--player-<seat>-... or --player-...)."""
    prefix = flagPrefix(players)
    roles = PopulationRoles(**optionsOf(PopulationRoles, args, prefix=prefix))
    ppo = populationPpoOf(args, players)
    return LeaguePopulation(roles=roles, ppo=ppo, **optionsOf(LeaguePopulation, args, prefix=prefix))


def warmUpStep(
    game: Game, config: LeagueConfig, args: argparse.Namespace, networks: dict[Population, NetworkSpec]
) -> None:
    """What the warm-up options ask: the whole warm-up, its next round, or its finish."""
    if args.warm_up:
        warmUp(game, args.curriculum, networks, config.roles, config.seed)
        return
    for curriculum in curricula(game, args.curriculum, networks, config.roles, config.seed):
        if args.warm_up_finish:
            print(f"{curriculum.population.name}: {curriculum.finish()}")
            continue
        done = curriculum.nextRound()
        print(f"{curriculum.population.name}: " + (f"round {done.number} done" if done else "warm-up finished"))


def runLeague(
    game: Game, config: LeagueConfig, args: argparse.Namespace, networks: dict[Population, NetworkSpec]
) -> None:
    """The warm-up if --curriculum names one, then the league's generations,
    logged to its folder."""
    with logToFile(config.folder / "league.log"):
        try:
            if args.curriculum is not None:
                warmUp(game, args.curriculum, networks, config.roles, config.seed)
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
        print(notStarted(config.name, populationsOf(game)))  # a look must not create the league
        return
    with Registry(paths.registryPath(config.folder)) as registry:
        if args.status:
            print(standings(registry, populationsOf(game)))
        elif args.best:
            print(export(registry, populationsOf(game), config.deployFolder))
        elif args.diagnose:
            report = runsReport(diagnose(game, registry, config.envs))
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


def notStarted(name: str, populations: tuple[Population, ...]) -> str:
    """What the status shows before league `name` has records: the warm-ups' progress."""
    lines = [f"league {name} hasn't started: no records yet (a league starts once its warm-up is done)"]
    return "\n".join(lines + (warmupProgress(populations) or ["no warm-ups on this machine"]))


if __name__ == "__main__":
    main()
