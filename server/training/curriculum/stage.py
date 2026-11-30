from dataclasses import dataclass
from typing import Optional


@dataclass
class Stage:
    """One rung of a curriculum: a training run (training/train.py) that stops as
    soon as the learner passes `passAt` (its win rate), or after `budget` decisions.

    opponent: the other side's policy (a bot name or a checkpoint).
    episode: "night" (night 1 only) or "game" (all four nights).
    fixedSeed: replay this one game in every episode (the easiest start).
    """

    name: str
    opponent: str
    episode: str
    passAt: float
    budget: int
    fixedSeed: Optional[int] = None
