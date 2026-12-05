from pymitter import EventEmitter

from whitechapel.env.commands.command import Command
from whitechapel.env.components.graph.graph_facade import GraphFacade
from whitechapel.env.components.track.actor import Actor
from whitechapel.env.components.track.tracking_facade import TrackingFacade
from whitechapel.env.fsm.illegal_command_error import IllegalCommandError
from whitechapel.env.fsm.transition import Transition


class State:
    """A phase of the game (env/fsm/fsm.py has the contract a state keeps)."""

    def __init__(self, ee: EventEmitter, trackingFacade: TrackingFacade, graphFacade: GraphFacade):
        self.ee = ee
        self.trackingFacade = trackingFacade
        self.graphFacade = graphFacade

    def processCmd(self, cmd: Command, actor: Actor) -> Transition | None:
        """Play a command; raises IllegalCommandError if the rules don't allow it now."""
        raise IllegalCommandError(cmd, self.getAvailableCommands(actor))

    def onEntry(self) -> Transition | None:
        return None

    def onExit(self):
        pass

    def getAvailableCommands(self, actor: Actor) -> list[Command]:
        """What this actor may play now: nothing, unless a state says otherwise."""
        return []
