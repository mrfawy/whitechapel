from dataclasses import dataclass

from rl.episode import Episode


@dataclass
class Stage:
    """One rung of a curriculum: a training run (training/train.py) that stops as
    soon as the learner passes `passAt` (its win rate), or after `budget` decisions.

    opponent: the other side's policy (a bot name or a checkpoint).
    episode: one night (night 1 only) or the whole game.
    fixedSeed: replay this one game in every episode (the easiest start).
    """

    name: str
    opponent: str
    episode: Episode
    passAt: float
    budget: int
    fixedSeed: int | None = None
