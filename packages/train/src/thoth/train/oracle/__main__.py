"""An agent against its game's oracles (`uv run oracle --game <game> <agent>`,
`make oracle ARGS="--game <game> <agent>"`): how far it is from perfect play.
For the person alone: the research agent never runs it nor reads what it writes.

    oracle --game <game> <agent> [--side <side>] [--games <n>]

In every seat the agent plays (its side's, or both in a symmetric game), it
plays the other seat's oracle (core/oracle_registry.py) --games games: its
score (a draw half a win) with its noise, and its wins, draws and losses; and
beside it perfect play's, the seat's own oracle against the same: the
ceiling. A seat whose rival has no oracle isn't measured; a seat with no oracle
of its own has no ceiling. A checkpoint plays its own side, and a bot the side
of the one population that has a bot of its name (--side says which when
both have one). Each measurement is printed and appended to
training/oracles/<game>/measurements.txt.
"""

import argparse
from datetime import datetime
from pathlib import Path

from thoth.agents.agent_side import agentSide
from thoth.agents.paths import portable
from thoth.core.config_options import addOptions, optionsOf
from thoth.core.game_registry import GAMES
from thoth.train import paths
from thoth.train.console import logToConsole
from thoth.train.oracle.oracle_measure import measureSeats
from thoth.train.oracle.oracle_settings import OracleSettings

MEASUREMENTS = "measurements.txt"


def main(argv: list[str] | None = None) -> None:
    logToConsole()
    args = commandParser().parse_args(argv)
    try:
        game = GAMES.load(args.game)
        side = agentSide(game, args.agent, args.side)
        settings = OracleSettings(**optionsOf(OracleSettings, args))
        seats = measureSeats(game, args.agent, side, settings)
    except ValueError as e:
        raise SystemExit(str(e)) from e
    heading = f"{datetime.now():%Y-%m-%d %H:%M}: {args.agent} as {side.value}, {settings.games} games a seat"
    text = "\n".join([heading, *(f"  {seat.line()}" for seat in seats)]) + "\n"
    print(text, end="")
    print(f"appended to {portable(appended(game.name, text))}")


def commandParser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--game", required=True, help="the game, by the name it registers")
    parser.add_argument("agent", help="the agent to measure: a checkpoint, or a bot by name")
    parser.add_argument("--side", default=None, help="the side of a bot both populations have one of by its name")
    addOptions(parser, OracleSettings)
    return parser


def appended(game: str, text: str) -> Path:
    """The measurement appended to the game's measurements; their file."""
    path = paths.ORACLE_RECORDS / game / MEASUREMENTS
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as file:
        file.write(text + "\n")
    return path


if __name__ == "__main__":
    main()
