from enum import Enum
import random
from components.graph.GraphFacade import GraphFacade
import networkx as nx
from collections import deque
import GraphTraversal as gt
import GraphLoader as gl
import NavTree as nt
import GameUtils
import GameState


from pymitter import EventEmitter

# notes:
# 3rd night : 1st move is consumed to move to second murder

import logging
import sys
from components.track.TrackingFacade import TrackingFacade
from events.GameEvent import ActorType, GameReset
from fsm.GameEndState import GameEndState, GameStatusReason

from fsm.GameFSM import GameFSM
import uuid


class GameStatus(Enum):
    IN_PROGRESS = 0
    JACK_WON = 1
    JACK_LOST = 2


class Game:
    def reset(self, seed=None, belief: bool = True):
        self.ee = EventEmitter()
        self.graphFacade = GraphFacade()

        self.trackingFacade = TrackingFacade(self.ee, self.graphFacade, seed=seed, belief=belief)

        self.fsm = GameFSM(self.ee, self.trackingFacade, self.graphFacade)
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

    def __init__(self, id=None, seed=None, belief: bool = True):
        """seed: seeds the belief tracker; seed Python's `random` yourself for the game.
        belief=False: no police belief tracking (faster; see BeliefTracker)."""
        self.reset(seed, belief)
        logging.info("=======")

        self.id = id if id else uuid.uuid4()
        self.currentState = None
        self.turn = None
        self.gameOver = False
        self.cache = {}
        # self.gPolice = gl.calcPoliceGraph(self.g)
        # self.gJack = gl.calcJackGraph(self.g)
        self.navGraph = nt.create()
        self.kills = []
        self.clues = []
        # self.kSteps = 0
        self.hideouts = []
        self.currentNight = {
            "id": self.trackingFacade.getNight(),
            "moves": GameUtils.getDefaultMoves(),
            "police": GameUtils.getDefaultPolice(5),
            "searches": {},
        }
        self.highlightedCrossings = []
        self.highlightedSpots = []
        self.highlightedEdges = []
        # self.advanceNight()

    def getPossibleStartLocations(self):
        base = ["n40", "n62", "n298", "n328", "n356", "n380", "n381", "n404"]
        return base

    def addKill(self, startIdx):
        nt.addNewNode(self.navGraph, startIdx, self.g)
        if startIdx not in self.clues:
            self.kills.append(startIdx)
        # self.startMove(self.getCurrentMove()["id"])
        self.cacheCandidates()

    def moveStep(self, isCoach=False, isAlley=False):
        validMoveExists = False
        if isCoach:
            if self.currentNight["coachLeft"] > 0:
                self.advanceJack(isCoach=True)
                self.advanceJack(isCoach=True)
                validMoveExists = nt.moveCoachStep(
                    self.navGraph,
                    self.g,
                    self.gJack,
                    self.kills,
                    self.clues,
                    self.kSteps,
                )
                self.currentNight["coachLeft"] = self.currentNight["coachLeft"] - 1
        elif isAlley:
            if self.currentNight["alleyLeft"] > 0:
                self.advanceJack(isAlley=True)
                validMoveExists = nt.moveAlleyStep(
                    self.navGraph,
                    self.g,
                    self.gJack,
                    self.kills,
                    self.clues,
                    self.kSteps,
                )
                self.currentNight["alleyLeft"] = self.currentNight["alleyLeft"] - 1
        else:
            self.advanceJack()
            validMoveExists = nt.moveNormalStep(
                self.navGraph,
                self.g,
                self.gJack,
                self.kills,
                self.clues,
                self.kSteps,
                self.getPoliceList(),
            )

        if not validMoveExists:
            self.gameOver = True

        self.kSteps = self.kSteps + 1
        self.cacheCandidates()

    def advanceNight(self):
        # print("advance night --------------")
        if self.currentNight["id"] == len(GameUtils.getNightSpecs()):
            self.gameOver = True
        else:
            # update hideouts
            if len(self.hideouts) == 0:
                self.hideouts = nt.getPossibleHideouts(self.navGraph)
            else:
                self.hideouts = list(
                    set(self.hideouts).intersection(
                        set(nt.getPossibleHideouts(self.navGraph))
                    )
                )

            nextNight = next(
                (
                    n
                    for n in GameUtils.getNightSpecs()
                    if n["id"] == self.currentNight["id"] + 1
                ),
                None,
            )

            if nextNight:
                self.turn = ""
                self.gameOver = False
                self.cache = {}
                self.navGraph = nt.create()
                self.kills = []
                self.clues = []
                self.kSteps = 0
                self.currentNight["id"] = nextNight["id"]
                self.currentNight["coachLeft"] = nextNight["maxCoach"]
                self.currentNight["alleyLeft"] = nextNight["maxAlley"]
                self.currentNight["killsLeft"] = nextNight["maxKills"]
                self.currentNight["moves"] = GameUtils.getDefaultMoves()
                self.currentNight["searches"] = {}
                # random.shuffle(self.currentNight['police']) #UNCOMMENT keep order or agents not to confuse RL

                self.cacheCandidates()

            self.changeState(StartMoveState(self))

    def cacheCandidates(self):
        self.cache["critical"] = nt.calcCandidateScores(
            self.navGraph, self.kSteps, self.kills, self.clues
        )

    def getCandidates(self):
        return self.cache["critical"]

    def futureCandidates(self, k):
        return nt.calcFutureCandidateScores(
            self.navGraph,
            self.g,
            self.gJack,
            self.kills,
            self.clues,
            self.kSteps,
            futureDeltaK=k,
        )

    def searchSpot(self, nodeIdx, hasClue=False):
        if hasClue:
            self.clues.append(nodeIdx)
            # print(f"clues:{self.clues}")
            nt.searchSpotClue(
                self.navGraph, nodeIdx, self.clues, self.kSteps, self.kills
            )
        else:
            nt.searchSpotEmpty(self.navGraph, nodeIdx, self.clues, self.kills)
            if nodeIdx in self.currentNight["searches"]:
                self.currentNight["searches"][nodeIdx].append(self.kSteps)
            else:
                self.currentNight["searches"][nodeIdx] = [self.kSteps]

        self.cacheCandidates()

    def getGameSate(self):
        gameState = {
            "id": self.id,
            "state": str(self.fsm.currentState.id),
            "turn": self.trackingFacade.getActiveActor().actorType,
            "gameOver": self.gameOver,
            "hideouts": [self.trackingFacade.getJackGoal().id],
            "navGraph": gl.getGraphAsJson(self.trackingFacade.beliefTracker.navGraph()),
            "night": {
                "current": {
                    "id": self.trackingFacade.getNight(),
                    "killsLeft": 10,
                    "jackMove": self.trackingFacade.getMove(),
                    "normalMovesLeft": self.trackingFacade.moveTracker.getMovesLeft(),
                    "jackLoc": self.trackingFacade.getJackLoc().id,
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
            "highlightedEdges": self.highlightedEdges,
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
