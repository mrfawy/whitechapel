import logging

from pymitter import EventEmitter

from commands.command import Command
from commands.game_commands import Noop
from components.graph.graph_facade import GraphFacade
from components.track.actor import Actor
from components.track.tracking_facade import TrackingFacade


class State:
    def __init__(self, ee: EventEmitter, trackingFacade: TrackingFacade, graphFacade: GraphFacade):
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

    def getAvailableCommands(self, actor: Actor) -> list[Command]:
        return [Noop()]
