from pymitter import EventEmitter
from components.graph.GraphFacade import GraphFacade
from components.track.TrackingFacade import TrackingFacade
from events.GameEvent import GameReset
from events.JackEvent import JackArrested, JackArrivedHideout, JackHasNoValidMoves

from fsm.FSM import FSM
from fsm.GameEndState import GameEndState, GameStatusReason
from fsm.GameOptions import GameOptions
from fsm.Level1State import Level1State
import fsm.Level2State as l2
import fsm.Level3State as l3
import fsm.Level4State as l4


class GameFSM(FSM):
    def __init__(
        self, ee: EventEmitter, trackingFacade: TrackingFacade, graphFacade: GraphFacade,
        options: GameOptions = GameOptions(),
    ):
        super(GameFSM, self).__init__(ee, trackingFacade, graphFacade)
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
                self.switchToState(
                    l2.Level2State(self.ee, self.trackingFacade, self.graphFacade, self.options)
                )

            elif n == 1:
                self.switchToState(
                    l3.Level3State(self.ee, self.trackingFacade, self.graphFacade, self.options)
                )

            elif n == 2:
                self.switchToState(
                    l4.Level4State(self.ee, self.trackingFacade, self.graphFacade, self.options)
                )

    def onGameReset(self, arg):
        self.switchToState(Level1State(self.ee, self.trackingFacade, self.graphFacade, self.options))
