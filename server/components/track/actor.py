from pydantic import BaseModel

from components.track.actor_type import ActorType


class Actor(BaseModel):
    """Who acts: Jack or one of the officers."""

    actorType: ActorType

    def __hash__(self):
        return hash(self.actorType)

    def __eq__(self, other):
        return isinstance(other, Actor) and self.actorType == other.actorType
