from collections.abc import Mapping
from dataclasses import dataclass


@dataclass(frozen=True)
class GameRow:
    """One played game of a trace (doc/telemetry.md, "What a trace holds"):
    only what a replay can't rebuild, in plain values.

    trace: the trace it belongs to (a run's evaluation: eval-<decisions>);
    game: its number in the trace; seed and episode: what a reset with them
    plays again (`TurnBasedEnv.gameSeed()`, one of `Game.episodes`); players:
    each side's player spec (a bot's name, a checkpoint's path), by the side's
    name; winner: the side that won, which a replay must reproduce (its check
    that it played the same game)."""

    trace: str
    game: int
    seed: int
    episode: str
    players: Mapping[str, str]
    winner: str
