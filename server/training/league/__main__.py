"""Run the self-play league, or show its standings.

make league                         # run forever (resumes where it stopped)
make league GENERATIONS=2 BUDGET=20000
make league IMPORTS="training/seeds/a.pt training/seeds/b.pt"
make league CURRICULUM=warmup1      # both mains start from that curriculum's networks
make league-status
make league-best                    # each side's deployment pick to training/deploy/<name>/
uv run --group train python -m training.league --help
"""

import argparse
import dataclasses
import re

from rl.side import Side
from training import paths
from training.console import logToConsole
from training.curriculum.curriculum import Curriculum
from training.league.deployment import export
from training.league.league import League
from training.league.league_config import LeagueConfig
from training.league.registry import Registry
from training.league.standings import standings
from training.network_arguments import addNetworkArguments, networkSpecOf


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
        "--curriculum",
        default=None,
        help="both mains start from this curriculum's networks (training/curricula/<name>/), "
        "instead of --start-jack and --start-police",
    )
    # the plain networks (a run keeps its parent's): the league hands the spec on
    addNetworkArguments(p, "the plain networks'")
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
        if args.startJack is not None or args.startPolice is not None:
            p.error("--curriculum names both start checkpoints: leave out --start-jack and --start-police")
        args.startJack, args.startPolice = (str(Curriculum.resultOf(args.curriculum, side)) for side in Side)

    config = LeagueConfig(
        name=args.name, network=networkSpecOf(args), **{f.name: getattr(args, f.name) for f in options}
    )
    with Registry(paths.registryPath(config.folder)) as registry:
        if args.status:
            print(standings(registry))
        elif args.best:
            print(export(registry, paths.DEPLOY / config.name))
        else:
            League(config, registry).run(args.generations)


if __name__ == "__main__":
    main()
