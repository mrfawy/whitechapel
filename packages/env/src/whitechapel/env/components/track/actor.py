from dataclasses import dataclass

from whitechapel.env.components.track.actor_type import ActorType


@dataclass(frozen=True)
class Actor:
    """Who acts: Jack or one of the officers."""

    actorType: ActorType
