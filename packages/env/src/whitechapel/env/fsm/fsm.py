from whitechapel.env.commands.command import Command
from whitechapel.env.components.track.actor import Actor
from whitechapel.env.fsm.illegal_command_error import IllegalCommandError
from whitechapel.env.fsm.state import State
from whitechapel.env.fsm.transition import Transition


class FSM:
    """A state machine of game phases. The contract every state keeps:

    - A state changes the game only by emitting events. The trackers and other
      observers listen to them; events never change the state.
    - A state says what comes next by returning a Transition from onEntry or
      processCmd (None: it goes on). The FSM builds the next state (nextState),
      calls the current state's onExit, then the next one's onEntry, which may
      return a Transition in turn (a night's start goes straight on to its
      setup, a random setup to the first turn). Transitions only go forward:
      nothing runs on behind a state that has been left.
    - An illegal command raises IllegalCommandError from the state, before anything
      changes.
    - An end state is final: nothing is legal in it, and switching away from it
      raises.
    """

    def __init__(self):
        self.currentState: State | None = None

    def isEndState(self, s: State | None) -> bool:
        raise NotImplementedError

    def nextState(self, transition: Transition) -> State:
        """The state a transition leads to, from the current one."""
        raise NotImplementedError

    def switchToState(self, s: State):
        if self.isEndState(self.currentState):
            raise RuntimeError(f"the game is over: no transition to {type(s).__name__}")
        if self.currentState is not None:
            self.currentState.onExit()
        self.currentState = s
        transition = s.onEntry()
        if transition is not None:
            self.switchToState(self.nextState(transition))

    def processCmd(self, command: Command, actor: Actor):
        if self.currentState is None:
            raise IllegalCommandError(command, [], "the game has not started")
        transition = self.currentState.processCmd(command, actor)
        if transition is not None:
            self.switchToState(self.nextState(transition))

    def getAvailableCommands(self, actor: Actor) -> list[Command]:
        if self.currentState is None:
            return []
        return self.currentState.getAvailableCommands(actor)
