"""Toy tic-tac-toe games recorded for the telemetry tests of draws: a drawn
game, then one that cross wins."""

from thoth.core.play_episode import playEpisode
from thoth.telemetry.recorder import Recorder
from thoth.telemetry.trace import Trace
from toychase.ordered_cells import DRAWING, OrderedCells
from toychase.tictactoe_side import TicTacToeSide
from toychase.toy import TICTACTOE

PLAYERS = {"cross": "ordered", "nought": "ordered"}  # the players' specs, as the trace names them
WINNING = {TicTacToeSide.cross: (0, 1, 2), TicTacToeSide.nought: (3, 4)}  # cross's top row


def drawnAndWon(name: str = "eval-0") -> Trace:
    """A trace of two games: the first drawn, the second won by cross."""
    recording = Recorder(TICTACTOE.env("game", frozenset()), TICTACTOE, "game", lambda: PLAYERS)
    recording.trace.name = name
    for seed, cells in ((5, DRAWING), (6, WINNING)):
        playEpisode(recording, {seat: OrderedCells(seat, order) for seat, order in cells.items()}, seed)
    return recording.trace
