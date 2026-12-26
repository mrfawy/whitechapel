from typing import Any

from gymnasium import spaces


class ActorObservationCritic:
    """A critic's representation that reads the actor's observation and nothing
    more (core/critic_representation.py): the default critic of a side that
    sees all it could know (Whitechapel's Jack, a game of full information),
    which a game registers for those sides."""

    def space(self, actorParts: spaces.Dict) -> spaces.Dict:
        return actorParts

    def observation(self, env: Any, actorObservation: dict) -> dict:
        return {}
