"""Run the self-play league, or show its standings.

    make league                         # run forever (resumes where it stopped)
    make league GENERATIONS=2 BUDGET=20000
    make league IMPORTS="training/seeds/a.pt training/seeds/b.pt"
    make league-status
    make league-best                    # each side's deployment pick to training/deploy/<name>/
    uv run --group train python -m training.league --help
"""

import argparse
import dataclasses
import re

from rl.networks import NETS, NetworkSpec
from training.league.deployment import export
from training.league.league import League
from training.league.league_config import DEPLOY, LeagueConfig
from training.league.registry import Registry
from training.league.standings import standings

HELP = {
    "budget": "decisions per training run (each side and role, each generation)",
    "epoch": "decisions between the training run's own evaluations",
    "envs": "parallel envs for training",
    "trainEval": "games per evaluation inside a training run",
    "evalGames": "games per evaluation match (the meta-game table)",
    "maxNetworks": "networks kept per side (bots, the latest main and the current exploiter are never pruned)",
    "pruneAfter": "only a network outside the Nash mix now and at the start of this many generations in a row is pruned",
    "seed": "base seed",
    "imports": "checkpoints that join the population when the league starts (any shape)",
    "startJack": "checkpoint Jack's main starts from in generation 1 (default: a plain network)",
    "startPolice": "checkpoint the police's main starts from in generation 1 (default: a plain network)",
    "nashShare": "share of a main's opponent mix drawn by the other side's Nash mix",
    "mainShare": "... against the other side's current main",
    "exploiterShare": "... against the other side's current exploiter",
    "uniformShare": "... against every member of the other side alike",
    "exploiters": "train an exploiter per side every generation",
    "exploiterTarget": "an exploiter restarts from scratch once it beats the main this often ...",
    "exploiterSpan": "... or after this many generations",
}


def main(argv=None):
    defaults = LeagueConfig()
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--name", default=defaults.name, help="league name: its data is in training/leagues/<name>/")
    p.add_argument("--generations", type=int, default=0, help="how many to run (0: forever)")
    p.add_argument("--status", action="store_true", help="print the standings and exit")
    p.add_argument("--best", action="store_true",
                   help="copy each side's deployment pick to training/deploy/<name>/ (jack.pt, police.pt, pick.txt) and exit")
    # the plain networks (a run keeps its parent's): the league hands the spec on
    p.add_argument("--net", choices=NETS, default=NetworkSpec.net, help="the plain networks' kind")
    p.add_argument("--hidden", type=int, default=NetworkSpec.hidden, help="the plain networks' width")
    p.add_argument("--layers", type=int, default=NetworkSpec.layers,
                   help="the plain networks' message-passing layers")
    for f in dataclasses.fields(LeagueConfig):
        if f.name in ("name", "dir", "network"):
            continue
        flag = "--" + re.sub(r"([A-Z])", r"-\1", f.name).lower()  # evalGames -> --eval-games
        default = getattr(defaults, f.name)
        if isinstance(default, list):
            p.add_argument(flag, nargs="*", default=default, dest=f.name, help=HELP.get(f.name))
        elif isinstance(default, bool):
            p.add_argument(flag, action=argparse.BooleanOptionalAction, default=default, dest=f.name,
                           help=HELP.get(f.name))
        else:
            p.add_argument(flag, type=type(default), default=default, dest=f.name, help=HELP.get(f.name))
    args = p.parse_args(argv)

    config = LeagueConfig(network=NetworkSpec(args.net, args.hidden, args.layers),
                          **{f.name: getattr(args, f.name) for f in dataclasses.fields(LeagueConfig)
                             if f.name not in ("dir", "network")})
    if args.status:
        print(standings(Registry(config.dir / "league.sqlite")))
        return
    if args.best:
        print(export(Registry(config.dir / "league.sqlite"), DEPLOY / config.name))
        return
    League(config, log=lambda line: print(line, flush=True)).run(args.generations)


if __name__ == "__main__":
    main()
