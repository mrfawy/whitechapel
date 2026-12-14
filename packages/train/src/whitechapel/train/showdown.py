"""Leagues' deployment picks against each other (doc/rl-review.md R3).

Every league's first side (Whitechapel: Jack) plays every league's second side
(the police), the same games for each pair; the table gives the first side's win
rate. Read it by column: against the same second side, the better first side
wins more; by row: against the same first side, the better second side lets it
win less. The picks come from `make remote-best` (training/leagues/<league>/deploy/).
`make showdown` plays the leagues packages/train/config/showdown.toml names.
"""

import argparse

from whitechapel.agents import makePolicy
from whitechapel.core.config_arguments import parseWithConfig
from whitechapel.core.metrics import WIN
from whitechapel.core.side import Side
from whitechapel.train import paths
from whitechapel.train.game_option import addGameOption, gameOf
from whitechapel.train.matches import matches
from whitechapel.train.win_record import WinRecord


def pick(league: str, side: Side) -> str:
    path = paths.LEAGUES / league / "deploy" / f"{side.value}.pt"
    if not path.exists():
        raise SystemExit(f"no {path}: run make remote-best (or make league-best) for league {league} first")
    return str(path)


def parseArgs(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    addGameOption(p)
    p.add_argument(
        "--leagues", nargs="*", default=[], help="leagues whose picks play (training/leagues/<league>/deploy/)"
    )
    p.add_argument("--games", type=int, default=400, help="games per pair")
    p.add_argument("--seed", type=int, default=0, help="the first game's seed; every pair plays the same games")
    args = parseWithConfig(p, argv)
    if not args.leagues:
        p.error("no leagues: name them in packages/train/config/showdown.toml (leagues = [...]) or with --leagues")
    return args


def main(argv: list[str] | None = None) -> None:
    game = gameOf(argv, __doc__)
    args = parseArgs(argv)
    first, second = game.sides
    width = max(len(name) for name in args.leagues) + 14
    lines = [
        f"{first.value}'s win rate (± two standard errors), {args.games} games per pair; "
        f"rows: whose {first.value}, columns: whose {second.value}",
        " " * width + "".join(f"{name + ' ' + second.value:>{width}}" for name in args.leagues),
    ]
    for firstLeague in args.leagues:
        row = f"{firstLeague + ' ' + first.value:<{width}}"
        for secondLeague in args.leagues:
            result = matches.play(
                game,
                makePolicy(game, first, pick(firstLeague, first)),
                makePolicy(game, second, pick(secondLeague, second)),
                args.games,
                args.seed,
            )
            estimate = WinRecord(result.rate(WIN, first) * result.games, result.games).estimate()
            rate, margin = estimate.value, estimate.margin
            row += f"{f'{rate:.0%} ± {margin:.0%}':>{width}}"
        lines.append(row)
        print(row, flush=True)
    report = "\n".join(lines)
    out = paths.LOGS / f"showdown-{'-'.join(args.leagues)}.txt"
    out.write_text(report + "\n")
    print(report)


if __name__ == "__main__":
    main()
