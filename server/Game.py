from enum import Enum
import logging
import sys
import uuid

from pymitter import EventEmitter

import GraphLoader as gl
from components.graph.GraphFacade import GraphFacade
from components.track.TrackingFacade import TrackingFacade
from events.GameEvent import ActorType, GameReset
from fsm.GameEndState import GameEndState, GameStatusReason
from fsm.GameFSM import GameFSM
from fsm.GameOptions import GameOptions


class GameStatus(Enum):
    IN_PROGRESS = 0
    JACK_WON = 1
    JACK_LOST = 2


class Game:
    def reset(self, seed=None, belief: bool = True, options: GameOptions = GameOptions()):
        self.ee = EventEmitter()
        self.graphFacade = GraphFacade()

        self.trackingFacade = TrackingFacade(self.ee, self.graphFacade, seed=seed, belief=belief)

        self.options = options
        self.fsm = GameFSM(self.ee, self.trackingFacade, self.graphFacade, options)
        self.ee.emit(GameReset.id, {"a": 1, "b": 2})
        self.policeColorMap = {
            ActorType.police_1: "red",
            ActorType.police_2: "blue",
            ActorType.police_3: "yellow",
            ActorType.police_4: "green",
            ActorType.police_5: "maroon",
        }

    def getStatus(self):
        if self.fsm.isEndState(self.fsm.currentState):
            end: GameEndState = self.fsm.currentState
            if end.reason == GameStatusReason.JackArrivedHideout:
                return GameStatus.JACK_WON
            else:
                return GameStatus.JACK_LOST
        return GameStatus.IN_PROGRESS

    def __init__(self, id=None, seed=None, belief: bool = True, options: GameOptions = GameOptions()):
        """seed: seeds the belief tracker; seed Python's `random` yourself for the game.
        belief=False: no police belief tracking (faster; see BeliefTracker).
        options: how the game is driven (fsm/GameOptions.py); the default is the
        training simulation."""
        if options.jackReported and not options.setupEntered:
            raise ValueError("a reported Jack needs an entered setup: his hideout and murder spot aren't drawn")
        self.reset(seed, belief, options)
        logging.info("=======")
        self.id = id if id else uuid.uuid4()

    def getGameSate(self):
        gameState = {
            "id": self.id,
            "state": str(self.fsm.currentState.id),
            "turn": self.trackingFacade.getActiveActor().actorType,
            "gameOver": self.getStatus() != GameStatus.IN_PROGRESS,
            "hideouts": [g.id for g in [self.trackingFacade.getJackGoal()] if g is not None],
            "navGraph": gl.getGraphAsJson(self.trackingFacade.beliefTracker.navGraph()),
            "night": {
                "current": {
                    "id": self.trackingFacade.getNight(),
                    "killsLeft": 10,
                    "jackMove": self.trackingFacade.getMove(),
                    "normalMovesLeft": self.trackingFacade.moveTracker.getMovesLeft(),
                    "jackLoc": getattr(self.trackingFacade.getJackLoc(), "id", None),  # None: reported Jack
                    "policeColorMap": self.policeColorMap,
                    "police": [
                        {"id": k, "node": v.id}
                        for k, v in self.trackingFacade.policeTracker._policeLoc.items()
                    ],
                    "kills": [
                        n.id for n in self.trackingFacade.jackTracker.killHistory
                    ],
                    "clues": [
                        n.id for n in self.trackingFacade.jackTracker.clueHistory
                    ],
                },
            },
            "highlightedCrossings": [
                c.id for c in self.trackingFacade.getActiveCrossings()
            ],
            "highlightedSpots": [s.id for s in self.trackingFacade.getActiveSpots()],
            "highlightedEdges": [],  # kept until the web client is rebuilt on the play sessions (R12)
            "candidate": [
                {"node": l.id, "score": s}
                for l, s in self.trackingFacade.getJackLocBelief().items()
                if s > 0
            ],
        }
        return gameState


def setupLogger():
    logging.basicConfig(
        filename="log.log",
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(module)s:%(funcName)s: %(message)s",
        datefmt="%H:%M:%S",
    )
    logging.getLogger().addHandler(logging.StreamHandler(sys.stdout))


if __name__ == "__main__":
    from ui.ui import UI

    setupLogger()
    g = Game("1")
    gui: UI = UI(g)
    gui.mainloop()
