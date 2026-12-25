from typing import Protocol

from thoth.core.policy import Policy
from thoth.core.side import Side


class PolicyMaker(Protocol):
    """What turns a player's spec (a bot name or a checkpoint) into a policy of
    the league's game: agents.makePolicy with the game bound
    (functools.partial), or a stand-in in tests."""

    def __call__(self, side: Side, spec: str, /) -> Policy: ...
