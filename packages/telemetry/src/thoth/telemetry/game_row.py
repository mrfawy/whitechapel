from collections.abc import Mapping
from dataclasses import dataclass

from thoth.core.episode_end import EpisodeEnd

DRAW = "draw"  # a drawn game's winner in a trace: no side won it


@dataclass(frozen=True)
class GameRow:
    """One played game of a trace:
    only what a replay can't rebuild, in plain values.

    trace: the trace it belongs to (a run's evaluation: eval-<decisions>);
    game: its number in the trace; seed and episode: what a reset with them
    plays again (`TurnBasedEnv.gameSeed()`, one of `Game.episodes`); players:
    each side's player spec (a bot's name, a checkpoint's path), by the side's
    name; winner: the side that won, or DRAW for a draw, which a replay must
    reproduce (its check that it played the same game)."""

    trace: str
    game: int
    seed: int
    episode: str
    players: Mapping[str, str]
    winner: str


def winnerName(end: EpisodeEnd) -> str:
    """How a trace records the winner of a game that ended so: its side's name, or DRAW."""
    return DRAW if end.winner is None else end.winner.value
