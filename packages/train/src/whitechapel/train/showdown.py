"""Leagues' deployment picks against each other (doc/rl-review.md R3).

Every league's pick of the game's first population (Whitechapel: player.jack)
plays every league's pick of its opponents (player.police; a symmetric game's:
the same population, from both seats), the same games for each pair; the table
gives the row pick's win rate. Read it by column: against the same opponent, the
better row pick wins more; by row: against the same row pick, the better column
pick lets it win less. The picks come from `make remote-best`
(training/leagues/<league>/deploy/). `make showdown` plays the leagues
packages/train/config/showdown.toml names.
"""

import argparse

from whitechapel.agents import makePolicy
from whitechapel.core.config_arguments import parseWithConfig
from whitechapel.core.game import Game
from whitechapel.core.metrics import WIN
from whitechapel.core.population import Population, populationsOf
from whitechapel.train import paths
from whitechapel.train.game_option import addGameOption, gameOf
from whitechapel.train.matches import matches
from whitechapel.train.matches.match_job import seated, seatings, shareOf
from whitechapel.train.win_record import WinRecord

GAMES_PER_PAIR = 400


def pick(league: str, population: Population) -> str:
    """The league's deployment pick for the population (training/leagues/<league>/deploy/<population>.pt)."""
    path = paths.LEAGUES / league / "deploy" / f"{population.name}.pt"
    if not path.exists():
        raise FileNotFoundError(f"no {path}: run make remote-best (or make league-best) for league {league} first")
    return str(path)


def parseArgs(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    addGameOption(p)
    p.add_argument(
        "--leagues", nargs="*", default=[], help="leagues whose picks play (training/leagues/<league>/deploy/)"
    )
    p.add_argument("--games", type=int, default=GAMES_PER_PAIR, help="games per pair")
    p.add_argument("--seed", type=int, default=0, help="the first game's seed; every pair plays the same games")
    args = parseWithConfig(p, argv)
    if not args.leagues:
        p.error("no leagues: name them in packages/train/config/showdown.toml (leagues = [...]) or with --leagues")
    return args


def showdown(game: Game, leagues: list[str], games: int, seed: int) -> str:
    """The table of every league's first population's pick against every
    league's pick of its opponents, each row printed as soon as it is played."""
    first = populationsOf(game)[0]
    second = first.opponents(game)
    width = max(len(name) for name in leagues) + 18
    lines = [
        f"the row pick's win rate (± two standard errors), {games} games per pair; "
        f"rows: whose {first.name}, columns: whose {second.name}",
        " " * width + "".join(f"{name + ' ' + second.name:>{width}}" for name in leagues),
    ]
    for firstLeague in leagues:
        row = f"{firstLeague + ' ' + first.name:<{width}}"
        for secondLeague in leagues:
            picks = (pick(firstLeague, first), pick(secondLeague, second))
            record = pairRecord(game, first, picks, games, seed)
            estimate = record.estimate()
            row += f"{f'{estimate.value:.0%} ± {estimate.margin:.0%}':>{width}}"
        lines.append(row)
        print(row, flush=True)
    return "\n".join(lines)


def pairRecord(game: Game, mine: Population, picks: tuple[str, str], games: int, seed: int) -> WinRecord:
    """The row pick's wins against the column pick (`picks`), over every seating
    (a symmetric game's both, each way round on the same seeds)."""
    rowPick, columnPick = picks
    ways = seatings(game, mine)
    record = WinRecord(0, 0)
    for i, first in enumerate(ways):
        firstSpec, secondSpec = seated(rowPick, columnPick, mineFirst=first)
        firstSeat, secondSeat = game.sides
        result = matches.play(
            game,
            makePolicy(game, firstSeat, firstSpec),
            makePolicy(game, secondSeat, secondSpec),
            shareOf(games, len(ways), i),
            seed,
        )
        record += WinRecord(result.rate(WIN, firstSeat if first else secondSeat) * result.games, result.games)
    return record


def main(argv: list[str] | None = None) -> None:
    game = gameOf(argv, __doc__)
    args = parseArgs(argv)
    try:
        report = showdown(game, args.leagues, args.games, args.seed)
    except FileNotFoundError as e:
        raise SystemExit(str(e)) from e
    out = paths.LOGS / f"showdown-{'-'.join(args.leagues)}.txt"
    out.write_text(report + "\n")
    print(report)


if __name__ == "__main__":
    main()
