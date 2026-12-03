"""Run the self-play league (doc/rl-review.md R6.3), or look at it.

`make league` runs the league that config/league.toml describes: first its
warm-up, if it isn't made yet, then the league, forever by default. It resumes
where it stopped. The other targets act on the same league:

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

from cli.config_arguments import parseWithConfig
from rl.side import Side
from training import paths
from training.console import logToConsole, logToFile
from training.curriculum.curriculum import Curriculum
from training.curriculum.progress import warmupProgress
from training.curriculum.warm_up import warmUp
from training.league.deployment import export
from training.league.league import League
from training.league.league_config import LeagueConfig
from training.league.progress import summary
from training.league.progress_plots import writeReport
from training.league.registry import Registry
from training.league.standings import standings
from training.network_arguments import addNetworkArguments, networkSpecOf

log = logging.getLogger(__name__)


def main(argv: list[str] | None = None) -> None:
    logToConsole()
    defaults = LeagueConfig()
    options = [f for f in dataclasses.fields(LeagueConfig) if "help" in f.metadata]
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--name", default=defaults.name, help="league name: its data is in training/leagues/<name>/")
    p.add_argument("--generations", type=int, default=0, help="how many to run (0: forever)")
    p.add_argument("--status", action="store_true", help="print the standings and exit")
    p.add_argument(
        "--best",
        action="store_true",
        help="copy each side's deployment pick to training/leagues/<name>/deploy/ (jack.pt, police.pt, pick.txt) "
        "and exit",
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
        "networks, instead of --base-jack and --base-police",
    )
    for side in Side:
        addNetworkArguments(p, f"the warm-up's new {side.value} network's", prefix=side.value)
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
    if args.curriculum is not None:
        if args.baseJack is not None or args.basePolice is not None:
            p.error("--curriculum names both base networks: leave out --base-jack and --base-police")
        args.baseJack, args.basePolice = (str(Curriculum.resultOf(args.curriculum, side)) for side in Side)

    config = LeagueConfig(name=args.name, **{f.name: getattr(args, f.name) for f in options})
    if args.status or args.best or args.report:
        look(config, args)
        return
    networks = {side: networkSpecOf(args, side.value) for side in Side}
    if args.warm_up:
        if args.curriculum is None:
            p.error("--warm-up makes the warm-up that --curriculum names")
        warmUp(args.curriculum, networks, config.imports, config.seed)
        return
    with logToFile(config.folder / "league.log"):
        try:
            if args.curriculum is not None:
                warmUp(args.curriculum, networks, config.imports, config.seed)
            if args.config is not None:
                keepConfig(args.config, config.folder)
            with Registry(paths.registryPath(config.folder)) as registry:
                League(config, registry).run(args.generations)
        except Exception:
            log.exception(f"league {config.name} stopped")
            raise


def look(config: LeagueConfig, args: argparse.Namespace) -> None:
    """Print the league's standings, deployment pick or report, as `args` asks."""
    if not paths.registryPath(config.folder).exists():
        print(notStarted(config.name))  # a look must not create the league
        return
    with Registry(paths.registryPath(config.folder)) as registry:
        if args.status:
            print(standings(registry))
        elif args.best:
            print(export(registry, config.deployFolder))
        else:
            for path in writeReport(registry, config.folder / "report"):
                print(path)
            print(summary(registry))


def keepConfig(file: Path, folder: Path) -> None:
    """A copy of the config file the league started with, in its folder."""
    kept = folder / "league.toml"
    if not kept.exists():
        folder.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(file, kept)


def notStarted(name: str) -> str:
    """What the status shows before league `name` has records: the warm-ups' progress."""
    lines = [f"league {name} hasn't started: no records yet (a league starts once its warm-up is done)"]
    return "\n".join(lines + (warmupProgress() or ["no warm-ups on this machine"]))


if __name__ == "__main__":
    main()
