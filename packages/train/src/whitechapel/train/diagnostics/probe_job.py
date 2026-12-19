from dataclasses import dataclass

from whitechapel.core.side import Side


@dataclass(frozen=True)
class ProbeJob:
    """A probe of one run (PolicyProbe): its side, its start and end networks
    (checkpoints), the opponents its end network plays (specs, drawn by
    `weights`), and the games and their first seed."""

    side: Side
    start: str
    end: str
    opponents: tuple[str, ...]
    weights: tuple[float, ...]
    games: int
    seed: int
