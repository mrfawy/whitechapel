import logging
from typing import List, Optional
from pymitter import EventEmitter

from commands.Command import Command, Noop
from components.graph.GraphFacade import GraphFacade
from components.track.ActiveActorTracker import Actor
from components.track.TrackingFacade import TrackingFacade


class State:
    def __init__(
        self, ee: EventEmitter, trackingFacade: TrackingFacade, graphFacade: GraphFacade
    ):
        self.ee = ee
        self.trackingFacade = trackingFacade
        self.graphFacade = graphFacade
        self.id = -1

    def processCmd(self, cmd, actor: Actor):
        if isinstance(cmd, Noop):
            logging.warning(f"{self} got NOOP, skipping....")
            return

    def onEntry(self):
        pass

    def onExit(self):
        pass

    def getAvailableCommands(self, actor: Actor) -> List[Command]:
        return [Noop()]
