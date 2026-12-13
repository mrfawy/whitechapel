import random

from pymitter import EventEmitter

from whitechapel.env.components.graph.graph_facade import GraphFacade
from whitechapel.env.components.track.tracking_facade import TrackingFacade
from whitechapel.env.events.emit import emit
from whitechapel.env.events.game_events import GameReset
from whitechapel.env.fsm.game_end_state import GameEndState
from whitechapel.env.fsm.game_fsm import GameFSM
from whitechapel.env.fsm.game_options import GameOptions
from whitechapel.env.fsm.game_status import GameStatus
from whitechapel.env.fsm.game_status_reason import GameStatusReason


class Game:
    def reset(self, seed=None, belief: bool = True, options: GameOptions = GameOptions()):
        self.ee = EventEmitter()
        self.graphFacade = GraphFacade()

        self.trackingFacade = TrackingFacade(self.ee, self.graphFacade, seed=seed, belief=belief)

        self.options = options
        self.rng = random.Random(seed)  # the game's own draws: the nights' setups (Hell)
        self.fsm = GameFSM(self.ee, self.trackingFacade, self.graphFacade, options, self.rng)
        emit(self.ee, GameReset())
        self.fsm.start()

    def getStatus(self):
        end = self.fsm.currentState
        if isinstance(end, GameEndState):
            if end.reason == GameStatusReason.JackArrivedHideout:
                return GameStatus.JACK_WON
            return GameStatus.JACK_LOST
        return GameStatus.IN_PROGRESS

    def __init__(self, seed=None, belief: bool = True, options: GameOptions = GameOptions()):
        """seed: seeds the game's draws (`rng`: the nights' random setups) and the
        belief tracker; None draws a seed from the OS.
        belief=False: no police belief tracking (faster; see BeliefTracker).
        options: how the game is driven (env/fsm/game_options.py); the default is the
        training simulation."""
        if options.jackReported and not options.setupEntered:
            raise ValueError("a reported Jack needs an entered setup: his hideout and murder spot aren't drawn")
        self.reset(seed, belief, options)
