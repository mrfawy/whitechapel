from dataclasses import dataclass


@dataclass(frozen=True)
class WarmUp:
    """What a side's new network copies before the league starts (the trainer's
    warm-up, doc/rl-review.md R6.6), as `Game.warmUp` gives it: the game knows
    which of its scripted policies plays sensibly (`teacher`), which of the other
    side's make varied games against it (`opponents`, in turn), and how many of
    the teacher's decisions make a recording (`decisions`, each kept with
    probability `keep`: a side whose decisions repeat each other keeps fewer).
    The trainer does the copying, from any game's warm-up."""

    teacher: str
    opponents: tuple[str, ...]
    decisions: int
    keep: float = 1.0
