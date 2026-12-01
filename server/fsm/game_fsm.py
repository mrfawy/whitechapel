from pymitter import EventEmitter

import fsm.level2_state as level2
import fsm.level3_state as level3
import fsm.level4_state as level4
from components.graph.graph_facade import GraphFacade
from components.track.tracking_facade import TrackingFacade
from events.game_events import GameReset
from events.jack_events import JackArrested, JackArrivedHideout, JackHasNoValidMoves
from fsm.fsm import FSM
from fsm.game_end_state import GameEndState
from fsm.game_options import GameOptions
from fsm.game_status_reason import GameStatusReason
from fsm.level1_state import Level1State


class GameFSM(FSM):
    def __init__(
        self,
        ee: EventEmitter,
        trackingFacade: TrackingFacade,
        graphFacade: GraphFacade,
        options: GameOptions = GameOptions(),
    ):
        super().__init__(ee, trackingFacade, graphFacade)
        self.options = options
        self.ee.on(GameReset.id, self.onGameReset)
        self.ee.on(JackArrivedHideout.id, self.onJackArrivedHideout)
        self.ee.on(JackHasNoValidMoves.id, self.onJackHasNoValidMoves)
        self.ee.on(JackArrested.id, self.onJackArrested)

    def isEndState(self, s) -> bool:
        return isinstance(s, GameEndState)

    def onJackArrested(self, ev: JackArrested):
        self.switchToState(
            GameEndState(
                self.ee,
                self.trackingFacade,
                self.graphFacade,
                jackWon=False,
                reason=GameStatusReason.JackArrested,
            )
        )

    def onJackHasNoValidMoves(self, ev: JackHasNoValidMoves):
        self.switchToState(
            GameEndState(
                self.ee,
                self.trackingFacade,
                self.graphFacade,
                jackWon=False,
                reason=GameStatusReason.JackHasNoValidMoves,
            )
        )

    def onJackArrivedHideout(self, ev: JackArrivedHideout):
        if self.trackingFacade.isLastNight():
            self.switchToState(
                GameEndState(
                    self.ee,
                    self.trackingFacade,
                    self.graphFacade,
                    jackWon=True,
                    reason=GameStatusReason.JackArrivedHideout,
                )
            )
        # next night
        else:
            n = self.trackingFacade.getNight()
            if n == 0:
                self.switchToState(level2.Level2State(self.ee, self.trackingFacade, self.graphFacade, self.options))

            elif n == 1:
                self.switchToState(level3.Level3State(self.ee, self.trackingFacade, self.graphFacade, self.options))

            elif n == 2:
                self.switchToState(level4.Level4State(self.ee, self.trackingFacade, self.graphFacade, self.options))

    def onGameReset(self, ev: GameReset):
        self.switchToState(Level1State(self.ee, self.trackingFacade, self.graphFacade, self.options))
