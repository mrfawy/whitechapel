from pymitter import EventEmitter

from whitechapel.env.commands.command import Command
from whitechapel.env.components.graph.graph_facade import GraphFacade
from whitechapel.env.components.graph.jack_location import JackLocation
from whitechapel.env.components.track.actor import Actor
from whitechapel.env.components.track.tracking_facade import TrackingFacade
from whitechapel.env.fsm.illegal_command_error import IllegalCommandError
from whitechapel.env.fsm.transition import Transition
from whitechapel.env.fsm.turn_phase import TurnPhase


class State:
    """A phase of the game (env/fsm/fsm.py has the contract a state keeps)."""

    def __init__(self, events: EventEmitter, trackingFacade: TrackingFacade, graphFacade: GraphFacade):
        self.events = events
        self.trackingFacade = trackingFacade
        self.graphFacade = graphFacade

    def processCmd(self, command: Command, actor: Actor) -> Transition | None:
        """Play a command; raises IllegalCommandError if the rules don't allow it now."""
        raise IllegalCommandError(command, self.getAvailableCommands(actor))

    def onEntry(self) -> Transition | None:
        return None

    def onExit(self):
        pass

    def getAvailableCommands(self, actor: Actor) -> list[Command]:
        """What this actor may play now: nothing, unless a state says otherwise."""
        return []

    def phase(self) -> TurnPhase:
        """Where in the turn the game waits in this state; a state the game never
        waits in (it moves on at once) has none."""
        raise RuntimeError(f"the game never waits in {type(self).__name__}")

    def choosableSpots(self) -> list[JackLocation]:
        """The spots the active officer may search or arrest at now; none outside the clue phase."""
        return []

    def searchedSpots(self) -> list[JackLocation]:
        """The spots the active officer has searched empty this turn; none outside the clue phase."""
        return []
