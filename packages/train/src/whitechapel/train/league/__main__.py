"""Run the self-play league (doc/rl-review.md R6.3), or look at it.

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
import dataclasses
import logging
import re
import shutil
from pathlib import Path

from whitechapel.core.config_arguments import parseWithConfig
from whitechapel.core.game import Game
from whitechapel.core.side import Side
from whitechapel.train import paths
from whitechapel.train.console import logToConsole, logToFile
from whitechapel.train.curriculum.curriculum import Curriculum
from whitechapel.train.curriculum.progress import warmupProgress
from whitechapel.train.curriculum.warm_up import warmUp
from whitechapel.train.game_option import addGameOption, gameOf
from whitechapel.train.league.deployment import export
from whitechapel.train.league.league import League
from whitechapel.train.league.league_config import EXPLOITER_BUDGET, MAIN_BUDGET, LeagueConfig
from whitechapel.train.league.progress import summary
from whitechapel.train.league.progress_plots import writeReport
from whitechapel.train.league.registry import Registry
from whitechapel.train.league.standings import standings
from whitechapel.train.network_arguments import addNetworkArguments, networkSpecOf
from whitechapel.train.role_arguments import addRoleArguments, rolesOf

log = logging.getLogger(__name__)


def main(argv: list[str] | None = None) -> None:
    logToConsole()
    game = gameOf(argv, __doc__)
    defaults = LeagueConfig()
    options = [f for f in dataclasses.fields(LeagueConfig) if "help" in f.metadata]
    baseFlags = " and ".join(f"--base-{side.value}" for side in game.sides)
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    addGameOption(p)
    p.add_argument("--name", default=defaults.name, help="league name: its data is in training/leagues/<name>/")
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
        "--report",
        action="store_true",
        help="write the progress plots to training/leagues/<name>/report/ and exit",
    )
    p.add_argument("--warm-up", action="store_true", help="make the warm-up (--curriculum) and exit")
    p.add_argument(
        "--curriculum",
        default=None,
        help="the warm-up (training/curricula/<name>/), made first if it isn't: its networks are the base "
        f"networks, instead of {baseFlags}",
    )
    for side in game.sides:
        p.add_argument(
            f"--base-{side.value}",
            default=None,
            dest=baseDest(side),
            help=f"{side.value}'s base network: the warm-up's (required unless --curriculum)",
        )
    for side in game.sides:
        p.add_argument(
            f"--{side.value}-main-budget",
            type=int,
            default=MAIN_BUDGET,
            dest=budgetDest(side, "main"),
            help=f"decisions per {side.value} main's training run, each generation (0: its weights never change)",
        )
        p.add_argument(
            f"--{side.value}-exploiter-budget",
            type=int,
            default=EXPLOITER_BUDGET,
            dest=budgetDest(side, "exploiter"),
            help=f"decisions per {side.value} exploiter's training run, each role and generation (0: never changes)",
        )
    addRoleArguments(p, game)
    for side in game.sides:
        addNetworkArguments(p, f"the warm-up's new {side.value} player's", prefix=side.value)
    for f in options:
        flag = "--" + re.sub(r"([A-Z])", r"-\1", f.name).lower()  # evalGames -> --eval-games
        default, text = getattr(defaults, f.name), f.metadata["help"]
        if isinstance(default, list):
            p.add_argument(flag, nargs="*", default=default, dest=f.name, help=text)
        elif isinstance(default, bool):
            p.add_argument(flag, action=argparse.BooleanOptionalAction, default=default, dest=f.name, help=text)
        else:
            valueType = str if default is None else type(default)  # a checkpoint, or none
            p.add_argument(flag, type=valueType, default=default, dest=f.name, help=text)
    args = parseWithConfig(p, argv)
    bases = {side.value: getattr(args, baseDest(side)) for side in game.sides}
    if args.curriculum is not None:
        if any(base is not None for base in bases.values()):
            p.error(f"--curriculum names both base networks: leave out {baseFlags}")
        bases = {side.value: str(Curriculum.resultOf(args.curriculum, side)) for side in game.sides}

    config = LeagueConfig(
        name=args.name,
        bases={value: base for value, base in bases.items() if base is not None},
        roles=rolesOf(args, game),
        mainBudgets={side.value: getattr(args, budgetDest(side, "main")) for side in game.sides},
        exploiterBudgets={side.value: getattr(args, budgetDest(side, "exploiter")) for side in game.sides},
        **{f.name: getattr(args, f.name) for f in options},
    )
    if args.status or args.best or args.report:
        look(game, config, args)
        return
    networks = {side: networkSpecOf(args, side.value) for side in game.sides}
    if args.warm_up:
        if args.curriculum is None:
            p.error("--warm-up makes the warm-up that --curriculum names")
        warmUp(game, args.curriculum, networks, config.roles, config.seed)
        return
    with logToFile(config.folder / "league.log"):
        try:
            if args.curriculum is not None:
                warmUp(game, args.curriculum, networks, config.roles, config.seed)
            if args.config is not None:
                keepConfig(args.config, config.folder)
            with Registry(paths.registryPath(config.folder)) as registry:
                left = remaining(registry, args.generations)
                if left is not None:
                    League(config, registry, game).run(left)
            log.info(
                f"league {config.name}: {args.generations} generations done; its pick is in "
                f"{config.deployFolder}, its report in {config.reportFolder}"
            )
        except Exception:
            log.exception(f"league {config.name} stopped")
            raise


def remaining(registry: Registry, generations: int) -> int | None:
    """How many generations League.run still has to run for the league to have
    `generations` (0: forever); None once it has them all."""
    if generations == 0:
        return 0
    left = generations - len(registry.generations(finishedOnly=True))
    return left if left > 0 else None


def budgetDest(side: Side, kind: str) -> str:
    """Where argparse keeps --<side>-main-budget (kind main) and --<side>-exploiter-budget."""
    return f"{side.value}_{kind}_budget"


def baseDest(side: Side) -> str:
    """Where argparse keeps --base-<side>."""
    return f"base_{side.value}"


def look(game: Game, config: LeagueConfig, args: argparse.Namespace) -> None:
    """Print the league's standings, deployment pick or report, as `args` asks."""
    if not paths.registryPath(config.folder).exists():
        print(notStarted(config.name, game.sides))  # a look must not create the league
        return
    with Registry(paths.registryPath(config.folder)) as registry:
        if args.status:
            print(standings(registry, game.sides))
        elif args.best:
            print(export(registry, game.sides, config.deployFolder))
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


def notStarted(name: str, sides: tuple[Side, Side]) -> str:
    """What the status shows before league `name` has records: the warm-ups' progress."""
    lines = [f"league {name} hasn't started: no records yet (a league starts once its warm-up is done)"]
    return "\n".join(lines + (warmupProgress(sides) or ["no warm-ups on this machine"]))


if __name__ == "__main__":
    main()
