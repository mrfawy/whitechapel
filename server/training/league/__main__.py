"""Run the self-play league, or show its standings.

    make league                         # run forever (resumes where it stopped)
    make league GENERATIONS=2 BUDGET=20000
    make league IMPORTS="training/seeds/a.pt training/seeds/b.pt"
    make league-status
    uv run --group train python -m training.league --help
"""

import argparse
import dataclasses
import re

from training.league.league import League
from training.league.league_config import LeagueConfig
from training.league.registry import Registry
from training.league.standings import standings

HELP = {
    "budget": "decisions per best response (each side, each generation)",
    "epoch": "decisions between the training run's own evaluations",
    "envs": "parallel envs for training",
    "trainEval": "games per evaluation inside a training run (picks the run's best checkpoint)",
    "evalGames": "games per evaluation match (the meta-game table)",
    "maxNetworks": "networks kept per side (bots and the latest champion are never pruned)",
    "hidden": "the plain networks' GNN width (a best response keeps its parent's shape)",
    "layers": "the plain networks' GNN message-passing layers",
    "seed": "base seed",
    "imports": "checkpoints that join the population when the league starts (any shape)",
}


def main(argv=None):
    defaults = LeagueConfig()
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--name", default=defaults.name, help="league name: its data is in training/leagues/<name>/")
    p.add_argument("--generations", type=int, default=0, help="how many to run (0: forever)")
    p.add_argument("--status", action="store_true", help="print the standings and exit")
    for f in dataclasses.fields(LeagueConfig):
        if f.name in ("name", "dir"):
            continue
        flag = "--" + re.sub(r"([A-Z])", r"-\1", f.name).lower()  # evalGames -> --eval-games
        default = getattr(defaults, f.name)
        if isinstance(default, list):
            p.add_argument(flag, nargs="*", default=default, dest=f.name, help=HELP.get(f.name))
        else:
            p.add_argument(flag, type=type(default), default=default, dest=f.name, help=HELP.get(f.name))
    args = p.parse_args(argv)

    config = LeagueConfig(**{f.name: getattr(args, f.name) for f in dataclasses.fields(LeagueConfig)
                             if f.name != "dir"})
    if args.status:
        print(standings(Registry(config.dir / "league.sqlite")))
        return
    League(config, log=lambda line: print(line, flush=True)).run(args.generations)


if __name__ == "__main__":
    main()
