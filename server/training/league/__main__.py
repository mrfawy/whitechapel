"""Run the self-play league, or show its standings.

make league                         # run forever (resumes where it stopped)
make league GENERATIONS=2 BUDGET=20000
make league IMPORTS="training/checkpoints/<run>/last.pt …"   # an earlier league's mains join the population
make league CURRICULUM=warmup1      # the warm-up first; its networks are the league's base networks
make league-status
make league-best                    # each side's deployment pick to training/deploy/<name>/
make league-report                  # the progress plots as PNGs in training/leagues/<name>/report/
uv run --group train python -m training.league --help
"""

import argparse
import dataclasses
import re

from rl.side import Side
from training import paths
from training.console import logToConsole
from training.curriculum.curriculum import Curriculum
from training.curriculum.progress import warmupProgress
from training.league.deployment import export
from training.league.league import League
from training.league.league_config import LeagueConfig
from training.league.progress import summary
from training.league.progress_plots import writeReport
from training.league.registry import Registry
from training.league.standings import standings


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
        help="copy each side's deployment pick to training/deploy/<name>/ (jack.pt, police.pt, pick.txt) and exit",
    )
    p.add_argument(
        "--report",
        action="store_true",
        help="write the progress plots to training/leagues/<name>/report/ and exit",
    )
    p.add_argument(
        "--curriculum",
        default=None,
        help="the base networks are this curriculum's (training/curricula/<name>/), "
        "instead of --base-jack and --base-police",
    )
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
    args = p.parse_args(argv)
    if args.curriculum is not None:
        if args.baseJack is not None or args.basePolice is not None:
            p.error("--curriculum names both base networks: leave out --base-jack and --base-police")
        args.baseJack, args.basePolice = (str(Curriculum.resultOf(args.curriculum, side)) for side in Side)

    config = LeagueConfig(name=args.name, **{f.name: getattr(args, f.name) for f in options})
    if (args.status or args.best or args.report) and not paths.registryPath(config.folder).exists():
        print(notStarted(config.name))  # a look must not create the league
        return
    with Registry(paths.registryPath(config.folder)) as registry:
        if args.status:
            print(standings(registry))
        elif args.best:
            print(export(registry, paths.DEPLOY / config.name))
        elif args.report:
            for path in writeReport(registry, config.folder / "report"):
                print(path)
            print(summary(registry))
        else:
            League(config, registry).run(args.generations)


def notStarted(name: str) -> str:
    """What the status shows before league `name` has records: the warm-ups' progress."""
    lines = [f"league {name} hasn't started: no records yet (a league starts once its warm-up is done)"]
    return "\n".join(lines + (warmupProgress() or ["no warm-ups on this machine"]))


if __name__ == "__main__":
    main()
