from enum import Enum


class Objective(str, Enum):
    """How a training run changes its side's network (doc/experiments.md): `ppo`
    plays its training opponents and learns from the games, round after round
    (train/ppo_run.py); `imitate` copies a teacher's moves in DAgger's rounds
    (train/imitation/imitate.py). A str enum: a run's record holds its value."""

    ppo = "ppo"
    imitate = "imitate"
