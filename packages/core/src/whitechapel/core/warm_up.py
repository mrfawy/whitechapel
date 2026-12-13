from dataclasses import dataclass


@dataclass(frozen=True)
class WarmUp:
    """How a side's warm-up (doc/rl-review.md R6.6) records its teacher, as
    `Game.warmUp` gives it: how many of the teacher's decisions make a recording
    (`decisions`, each kept with probability `keep`: a side whose decisions
    repeat each other keeps fewer). The teacher, and the other side's pool it
    plays, are the config's; the trainer does the copying, for any game."""

    decisions: int
    keep: float = 1.0
