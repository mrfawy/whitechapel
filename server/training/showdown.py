"""Leagues' deployment picks against each other (doc/rl-review.md R3).

Every league's Jack plays every league's police, the same games for each pair;
the table gives Jack's win rate. Read it by column: against the same police, the
better Jack wins more; by row: against the same Jack, the better police lets him
win less. The picks come from `make remote-best LEAGUE=…` (training/deploy/<league>/).

    make showdown LEAGUES="mx2 gat1" GAMES=400
    uv run --group train python -m training.showdown --help
"""

import argparse
import math
from pathlib import Path

from rl.policies import make
from rl.side import Side
from training import train
from training.league import matches
from training.league.league_config import DEPLOY


def pick(league: str, side: Side) -> str:
    path = DEPLOY / league / f"{side.value}.pt"
    if not path.exists():
        raise SystemExit(f"no {path}: run make remote-best LEAGUE={league} (or make league-best) first")
    return str(path)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--leagues", nargs="+", required=True, help="leagues whose picks play (training/deploy/<league>/)")
    p.add_argument("--games", type=int, default=400, help="games per pair")
    p.add_argument("--seed", type=int, default=0, help="the first game's seed; every pair plays the same games")
    args = p.parse_args(argv)

    width = max(len(name) for name in args.leagues) + 14
    lines = [
        f"Jack's win rate (± 95%), {args.games} games per pair; rows: whose Jack, columns: whose police",
        " " * width + "".join(f"{name + ' police':>{width}}" for name in args.leagues),
    ]
    for jackLeague in args.leagues:
        row = f"{jackLeague + ' Jack':<{width}}"
        for policeLeague in args.leagues:
            result = matches.play(
                make(Side.jack, pick(jackLeague, Side.jack)),
                make(Side.police, pick(policeLeague, Side.police)),
                args.games,
                args.seed,
            )
            rate = result.jackScore
            margin = 1.96 * math.sqrt(rate * (1 - rate) / result.games)
            row += f"{f'{rate:.0%} ± {margin:.0%}':>{width}}"
        lines.append(row)
        print(row, flush=True)
    report = "\n".join(lines)
    out = Path(train.TB_LOGS).parent / f"showdown-{'-'.join(args.leagues)}.txt"
    out.write_text(report + "\n")
    print(report)


if __name__ == "__main__":
    main()
