from pymitter import EventEmitter

from whitechapel.env.components.track.actor import Actor
from whitechapel.env.events.game_events import ActorActivated


class ActiveActorTracker:
    """Who acts now: nobody before the first night's setup."""

    def __init__(self, events: EventEmitter):
        self.activeActor: Actor | None = None
        events.on(ActorActivated.id, self.onActorActivated)

    def onActorActivated(self, ev: ActorActivated):
        self.activeActor = Actor(actorType=ev.actorType)
