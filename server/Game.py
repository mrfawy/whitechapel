import random
from components.ActiveActorTracker import ActiveActorTracker
from components.ActiveSpotTracker import ActiveSpotTracker
from components.graph.BoardGraph import BoardGraph
from components.graph.JackGraph import JackGraph
from components.JackTracker import JackTracker
from components.graph.PoliceGraph import PoliceGraph
from components.PoliceTracker import PoliceTracker
import networkx as nx
from collections import deque
import GraphTraversal as gt
import GraphLoader as gl
import GameUtils
import GameState

from components.NightTracker import NightTracker
from components.MoveTracker import MoveTracker

from pymitter import EventEmitter

# notes:
# 3rd night : 1st move is consumed to move to second murder

import logging
import sys
from events.GameEvent import GameReset

from fsm.GameFSM import GameFSM
import uuid


class Game:
    def reset(self):
        self.nightTracker = NightTracker(self.ee)
        self.moveTracker = MoveTracker(self.ee)
        self.policeTracker = PoliceTracker(self.ee, self.gPolice)
        self.jackTracker = JackTracker(self.ee, self.gJack, self.gBoard)
        self.activeActorTracker = ActiveActorTracker(self.ee)
        self.activeSpotTracker = ActiveSpotTracker(self.ee)

        self.fsm = GameFSM(
            self.ee, self.jackTracker, self.policeTracker, self.activeActorTracker
        )
        self.ee.emit(GameReset.id, {"a": 1, "b": 2})

    def __init__(self, id=None):
        self.ee = EventEmitter()
        g: nx.Graph = gl.loadGraph()
        self.gBoard = BoardGraph(g)
        self.gPolice = PoliceGraph(gl.calcPoliceGraph(g))
        self.gJack = JackGraph(gl.calcJackGraph(g))

        self.reset()
        logging.info("=======")

        self.id = id if id else uuid.uuid4()
        self.currentState = None
        self.turn = None
        self.gameOver = False
        self.cache = {}
        # self.gPolice = gl.calcPoliceGraph(self.g)
        # self.gJack = gl.calcJackGraph(self.g)
        # self.navGraph = nt.create()
        # self.kills = []
        # self.clues = []
        # self.kSteps = 0
        # self.hideouts = []
        # self.currentNight = {
        #     "id": 0,
        #     "moves": GameUtils.getDefaultMoves(),
        #     "police": GameUtils.getDefaultPolice(policeCount),
        #     "searches": {},
        # }
        # self.highlightedCrossings = []
        # self.highlightedSpots = []
        # self.highlightedEdges = []
        # self.advanceNight()

    def getPossibleStartLocations(self):
        base = ["n40", "n62", "n298", "n328", "n356", "n380", "n381", "n404"]
        return base

    def getMovesLeft(self):
        for i, move in enumerate(self.currentNight["moves"]):
            if move["type"] == "start":
                return len(self.currentNight["moves"]) - i - self.kSteps - 1

    def changeState(self, gameState: GameState.GameState):
        self.currentState = gameState

    def getPoliceList(self):
        return self.currentNight["police"]

    def getBoardGraph(self):
        return self.g

    def startMove(self, moveId):
        # assert no start exists
        assert not [m for m in self.currentNight["moves"] if m["type"] == "start"]
        # assert moveId is a valid move
        assert moveId in [m["id"] for m in self.currentNight["moves"]]

        move = next(filter(lambda m: m["id"] == moveId, self.currentNight["moves"]))
        move["type"] = "start"
        move["hasJack"] = True

    def getCurrentMove(self):
        return next(filter(lambda m: m["hasJack"], self.currentNight["moves"]))

    def advanceJack(self, isCoach=False, isAlley=False):
        for i in range(0, len(self.currentNight["moves"])):
            if self.currentNight["moves"][i]["hasJack"]:
                if i in range(len(self.currentNight["moves"])):
                    self.currentNight["moves"][i]["hasJack"] = False
                    self.currentNight["moves"][i + 1]["hasJack"] = True

                    if isAlley:
                        self.currentNight["moves"][i]["type"] = "alley"
                    elif isCoach:
                        self.currentNight["moves"][i]["type"] = "coach"
                    return
                else:
                    self.gameOver = True
                    return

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
            "state": self.currentState.type,
            "turn": self.turn,
            "gameOver": self.gameOver,
            "hideouts": self.hideouts,
            "navGraph": gl.getGraphAsJson(self.navGraph),
            "night": {
                "current": self.currentNight,
                "kills": list(set(self.kills)),
                "clues": list(set(self.clues)),
            },
            "highlightedCrossings": self.highlightedCrossings,
            "highlightedSpots": self.highlightedSpots,
            "highlightedEdges": self.highlightedEdges,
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
