from typing import List, Optional
from pymitter import EventEmitter

from commands.Command import Command
from components.graph.GraphFacade import GraphFacade
from components.track.TrackingFacade import TrackingFacade


class State:
    def __init__(
        self, ee: EventEmitter, trackingFacade: TrackingFacade, graphFacade: GraphFacade
    ):
        self.ee = ee
        self.trackingFacade = trackingFacade
        self.graphFacade = graphFacade

    def processCmd(self, cmd):
        raise ValueError(f"unsuppported cmd:{cmd}")

    def onEntry(self):
        pass

    def onExit(self):
        pass

    def getAvailableCommands(self) -> List[Command]:
        return []
