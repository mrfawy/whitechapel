from typing import Any, Protocol, runtime_checkable

from gymnasium import spaces


@runtime_checkable
class ActorRepresentation(Protocol):
    """What a side's actor sees and how its choices are numbered: a modelling
    of the game, one of several a game may register for a side, by name
    (core/representation_registry.py). It reads only the side's view
    (`TurnBasedEnv.sideView`), what the side may know under the rules, so it
    plays wherever a trained player plays, and can't use what the side can't
    see. It is a function of the view: the same view gives the same
    observation; what it remembers of a game it reads from the view's record.

    reads: the game's optional parts it needs running (`Game.env`; Whitechapel's
      police belief)."""

    @property
    def reads(self) -> frozenset[str]: ...

    def observationSpace(self) -> spaces.Dict:
        """Its observation's parts (an observation's OBSERVATION)."""
        ...

    def actionCount(self) -> int:
        """How many choices it numbers: the actor network's outputs."""
        ...

    def observation(self, view: Any) -> dict:
        """The actor's observation of the side's view."""
        ...

    def actions(self, view: Any, legal: list[int]) -> dict[int, int]:
        """Its choices at the view, each its index -> the one game action it plays,
        for the game's legal actions `legal` (none when the side isn't to move)."""
        ...
