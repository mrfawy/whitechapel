from pymitter import EventEmitter

from components.graph.graph_facade import GraphFacade
from components.track.tracking_facade import TrackingFacade
from events.emit import emit
from events.game_events import GameReset
from fsm.game_end_state import GameEndState
from fsm.game_fsm import GameFSM
from fsm.game_options import GameOptions
from fsm.game_status import GameStatus
from fsm.game_status_reason import GameStatusReason


class Game:
    def reset(self, seed=None, belief: bool = True, options: GameOptions = GameOptions()):
        self.ee = EventEmitter()
        self.graphFacade = GraphFacade()

        self.trackingFacade = TrackingFacade(self.ee, self.graphFacade, seed=seed, belief=belief)

        self.options = options
        self.fsm = GameFSM(self.ee, self.trackingFacade, self.graphFacade, options)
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
        """seed: seeds the belief tracker; seed Python's `random` yourself for the game.
        belief=False: no police belief tracking (faster; see BeliefTracker).
        options: how the game is driven (fsm/game_options.py); the default is the
        training simulation."""
        if options.jackReported and not options.setupEntered:
            raise ValueError("a reported Jack needs an entered setup: his hideout and murder spot aren't drawn")
        self.reset(seed, belief, options)
