from pydantic import BaseModel

from events.game_events import ActorType


class Actor(BaseModel):
    """Who acts: Jack or one of the officers."""

    actorType: ActorType

    def __hash__(self):
        return hash(self.actorType)

    def __eq__(self, other):
        return isinstance(other, Actor) and self.actorType == other.actorType
