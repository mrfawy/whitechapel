from dataclasses import dataclass


@dataclass(frozen=True)
class WarmUp:
    """How an imitate run (a warm-up) records the side's teacher, as
    `Game.warmUp` gives it: how many of the teacher's decisions make a recording
    (`decisions`, each kept with probability `keep`: a side whose decisions
    repeat each other keeps fewer). The teacher, and the opponents it plays,
    are the run config's; the trainer does the copying, for any game."""

    decisions: int
    keep: float = 1.0
