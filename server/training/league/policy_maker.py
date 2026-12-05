from typing import Protocol

from rl.policies import Policy
from rl.side import Side


class PolicyMaker(Protocol):
    """What turns a player's spec (a bot name or a checkpoint) into a policy:
    agents.makePolicy, or a stand-in in tests."""

    def __call__(self, side: Side, spec: str, /) -> Policy: ...
