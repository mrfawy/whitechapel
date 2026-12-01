from pymitter import EventEmitter

from commands.command import Command
from components.graph.graph_facade import GraphFacade
from components.track.actor import Actor
from components.track.tracking_facade import TrackingFacade
from fsm.illegal_command import IllegalCommand


class State:
    def __init__(self, ee: EventEmitter, trackingFacade: TrackingFacade, graphFacade: GraphFacade):
        self.ee = ee
        self.trackingFacade = trackingFacade
        self.graphFacade = graphFacade
        self.id = -1

    def processCmd(self, cmd: Command, actor: Actor):
        """Play a command; raises IllegalCommand if the rules don't allow it now."""
        raise IllegalCommand(cmd, self.getAvailableCommands(actor))

    def onEntry(self):
        pass

    def onExit(self):
        pass

    def getAvailableCommands(self, actor: Actor) -> list[Command]:
        """What this actor may play now: nothing, unless a state says otherwise."""
        return []
