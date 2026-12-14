import random

from pymitter import EventEmitter

from whitechapel.env.components.graph.graph_facade import GraphFacade
from whitechapel.env.components.track.belief.belief_settings import BeliefSettings
from whitechapel.env.components.track.tracking_facade import TrackingFacade
from whitechapel.env.events.emit import emit
from whitechapel.env.events.game_events import GameReset
from whitechapel.env.fsm.game_end import GameEnd
from whitechapel.env.fsm.game_end_state import GameEndState
from whitechapel.env.fsm.game_fsm import GameFSM
from whitechapel.env.fsm.game_mode import GameMode


class Game:
    def reset(self, seed: int | None, belief: BeliefSettings | None, mode: GameMode):
        self.ee = EventEmitter()
        self.graphFacade = GraphFacade()

        self.trackingFacade = TrackingFacade(self.ee, self.graphFacade, seed=seed, belief=belief)

        self.mode = mode
        self.rng = random.Random(seed)  # the game's own draws: the nights' setups (Hell)
        self.fsm = GameFSM(self.ee, self.trackingFacade, self.graphFacade, mode, self.rng)
        emit(self.ee, GameReset())
        self.fsm.start()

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
