"""Observations of the toy game at a side's turn, for the networks' tests."""

import itertools
import random

from whitechapel.toy.toy_env import ToyEnv
from whitechapel.toy.toy_side import ToySide


def observeTurn(env: ToyEnv, side: ToySide, seed: int = 3) -> dict:
    """An observation of `side` on its own turn: random play from `seed` until
    then (from the next seeds while a game ends before it)."""
    for attempt in itertools.count(seed):
        env.reset(seed=attempt)
        rng = random.Random(attempt)
        while env.agent_selection != side and not env.terminations[side]:
            env.step(rng.choice(env.legalActions()))
        if not env.terminations[side]:
            return env.observe(side)
    raise AssertionError("unreachable: itertools.count never ends")
