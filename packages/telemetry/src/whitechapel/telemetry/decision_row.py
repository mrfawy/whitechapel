from dataclasses import dataclass


@dataclass(frozen=True)
class DecisionRow:
    """One decision of a traced game, by either side: its game's number, its
    place in the game (from 0), the side that took it (by its name) and its
    move. Everything else about it (what was legal, its kind, its reward, the
    position's facts, what its player thought) comes back by replaying the
    game to it (telemetry/replay.py)."""

    game: int
    step: int
    side: str
    action: int
