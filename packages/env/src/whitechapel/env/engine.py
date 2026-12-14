import random

from pymitter import EventEmitter

from whitechapel.env.components.graph.graph_facade import GraphFacade
from whitechapel.env.components.graph.jack_location import JackLocation
from whitechapel.env.components.track.belief.belief_settings import BeliefSettings
from whitechapel.env.components.track.tracking_facade import TrackingFacade
from whitechapel.env.events.emit import emit
from whitechapel.env.events.game_events import GameReset
from whitechapel.env.fsm.game_end import GameEnd
from whitechapel.env.fsm.game_end_state import GameEndState
from whitechapel.env.fsm.game_fsm import GameFSM
from whitechapel.env.fsm.game_mode import GameMode
from whitechapel.env.fsm.state import State
from whitechapel.env.fsm.turn_phase import TurnPhase


class Engine:
    def reset(self, seed: int | None, belief: BeliefSettings | None, mode: GameMode):
        self.events = EventEmitter()
        self.graphFacade = GraphFacade()

        self.trackingFacade = TrackingFacade(self.events, self.graphFacade, seed=seed, belief=belief)

        self.mode = mode
        self.rng = random.Random(seed)  # the game's own draws: the nights' setups (Hell)
        self.fsm = GameFSM(self.events, self.trackingFacade, self.graphFacade, mode, self.rng)
        emit(self.events, GameReset())
        self.fsm.start()

    def phase(self) -> TurnPhase:
        """Where in the turn the game waits (each state answers its own)."""
        return self._state().phase()

    def choosableSpots(self) -> list[JackLocation]:
        """The spots the active officer may search or arrest at now; none outside the clue phase."""
        return self._state().choosableSpots()

    def searchedSpots(self) -> list[JackLocation]:
        """The spots the active officer has searched empty this turn; none outside the clue phase."""
        return self._state().searchedSpots()

    def _state(self) -> State:
        """The state the game waits in (there is one from the reset on)."""
        state = self.fsm.currentState
        if state is None:
            raise RuntimeError("the game hasn't started: reset it first")
        return state

    def end(self) -> GameEnd | None:
        """How the game ended; None while it goes on."""
        state = self.fsm.currentState
        return state.end if isinstance(state, GameEndState) else None

    def __init__(
        self,
        seed: int | None = None,
        belief: BeliefSettings | None = BeliefSettings(),
        mode: GameMode = GameMode.simulated,
    ):
        """seed: seeds the game's draws (`rng`: the nights' random setups) and the
        belief tracker; None draws a seed from the OS.
        belief: the police belief's settings; None tracks none (faster; UntrackedBelief).
        mode: how the game is driven (env/fsm/game_mode.py); the default is the
        training simulation."""
        self.reset(seed, belief, mode)
