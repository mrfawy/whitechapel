import random
from typing import Protocol

from whitechapel.core.policy import Policy
from whitechapel.core.side import Side


class Opponents(Protocol):
    """What a learner plays against: for whichever seat it leaves free, the
    next episode's opponent, made for that seat (train/policy_mix.py)."""

    @property
    def name(self) -> str: ...

    @property
    def reads(self) -> frozenset[str]:
        """What any of them reads (`Policy.reads`), for the env to run."""
        ...

    def next(self, seat: Side, rng: random.Random) -> Policy:
        """The opponent for the next episode, playing `seat`."""
        ...
