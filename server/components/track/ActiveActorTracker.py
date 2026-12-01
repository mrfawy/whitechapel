from pymitter import EventEmitter

from components.track.Actor import Actor
from events.GameEvent import ActorActivated


class ActiveActorTracker:
    def __init__(self, ee: EventEmitter):
        super().__init__()
        self.ee = ee

        self.reset()

        self.ee.on(ActorActivated.id, self.onActorActivated)

    def reset(self):
        self.activeActor: Actor = None

    def onActorActivated(self, ev: ActorActivated):
        self.activeActor = Actor(actorType=ev.actorType)
