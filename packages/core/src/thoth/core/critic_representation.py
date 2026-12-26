from typing import Any, Protocol

from gymnasium import spaces


class CriticRepresentation(Protocol):
    """What a side's critic reads, in training only: a modelling of the game a
    game may register for a side, by name (core/representation_registry.py).
    Its view is the whole game: it reads the game's environment, the hidden
    truth included, since a critic that knows more trains a better actor and
    is left behind with training; a trained player never computes it.

    Its space is the critic's whole input: any of the actor's observation's
    parts it keeps (by their keys), and parts of its own, made by `observation`.
    What it keeps of the actor's is read from the actor's observation, never
    copied (core/represented_side.py)."""

    def space(self, actorParts: spaces.Dict) -> spaces.Dict:
        """The critic's input, given the actor's observation's parts: those it keeps, and its own."""
        ...

    def observation(self, env: Any, actorObservation: dict) -> dict:
        """Its own parts (those of its space the actor's observation hasn't), from
        the game's environment and the actor's observation, already made."""
        ...
