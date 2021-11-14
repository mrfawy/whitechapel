import networkx as nx
from collections import deque
import GraphTraversal as gt
import GraphLoader as gl
import NavTree as nt
import GameState
import GameUtils

# notes:
# coach count as 2 moves
# 3rd night : 1st move is consumed to move to second murder


class Game:
    def __init__(self, id, graph: nx.Graph) -> None:
        self.id = id
        self.g = graph
        self.gameOver = False
        self.gPolice = gl.calcPoliceGraph(self.g)
        self.gJack = gl.calcJackGraph(self.g)
        self.start = []
        self.navTree = nt.create()
        self.kills = []
        self.clues = []

        self.currentNight = {
            "id": 1,
            "coachLeft": 3,
            "alleyLeft": 3,
            "killsLeft": 1,
            "moves": GameUtils.getDefaultMoves(),
            "police": GameUtils.getDefaultPolice()
        }
        self.nightspecs = [
            {
                "id": 1,
                "maxkills": 1,
                "maxcoach": 3,
                "maxalley": 2,
            },
            {
                "id": 2,
                "maxkills": 1,
                "maxcoach": 2,
                "maxalley": 2,
            },
            {
                "id": 3,
                "maxkills": 2,
                "maxcoach": 2,
                "maxalley": 1,
            },
            {
                "id": 4,
                "maxkills": 2,
                "maxcoach": 1,
                "maxalley": 1,
            }

        ]

        self.cache = {}

    def getBoardGraph(self):
        return self.g

    def startMove(self, moveId):
        for i in range(0, len(self.currentNight['moves'])):
            if self.currentNight['moves'][i]['id'] == moveId:
                self.currentNight['moves'][i]['type'] = 'start'
                self.currentNight['moves'][i]['hasJack'] = True

    def placePolice(self, policeId, node):
        for p in self.currentNight["police"]["positions"]:
            if p['id'] == policeId:
                p['node'] = node

    def advanceJack(self, isCoach=False, isAlley=False):
        for i in range(0, len(self.currentNight['moves'])):
            if self.currentNight['moves'][i]['hasJack']:
                if i < len(self.currentNight['moves'])-1:
                    self.currentNight['moves'][i]['hasJack'] = False
                    self.currentNight['moves'][i+1]['hasJack'] = True

                    if isAlley:
                        self.currentNight['moves'][i]['type'] = 'alley'
                    elif isCoach:
                        self.currentNight['moves'][i]['type'] = 'coach'
                    return
                else:
                    self.gameOver = True
                    return

    def addKill(self, startIdx):
        nt.appendToRoot(self.navTree, startIdx)
        nt.moveNormalStep(self.navTree, self.gJack)
        if startIdx not in self.clues:
            self.kills.append(startIdx)
        self.cacheCandidates()

    def moveStep(self, isCoach=False, isAlley=False):
        if (isCoach):
            if (self.currentNight['coachLeft'] > 0):
                self.advanceJack(isCoach=True)
                self.advanceJack(isCoach=True)
                nt.moveCoachStep(self.navTree, self.gJack)
                self.currentNight['coachLeft'] = self.currentNight['coachLeft']-1
        elif(isAlley):
            if (self.currentNight['alleyLeft'] > 0):
                self.advanceJack(isAlley=True)
                nt.moveAlleyStep(self.navTree, self.gJack)
                self.currentNight['alleyLeft'] = self.currentNight['alleyLeft']-1
        else:
            self.advanceJack()
            nt.moveNormalStep(self.navTree, self.gJack)

        self.cacheCandidates()

    def advanceNight(self):
        if self.currentNight['id'] == len(self.nightSpecs):
            self.gameOver = True
        else:
            nextNight = next(
                (n for n in self.nightSpecs if n['id'] == self.currentNight['id']+1), None)

            if nextNight:
                self.navTree = nt.create()
                self.cacheCandidates()
                self.clues = []
                self.kills = []
                self.currentNight["id"] = nextNight["id"]
                self.currentNight["coachLeft"] = nextNight["maxCoach"]
                self.currentNight["alleyLeft"] = nextNight["maxAlley"]
                self.currentNight["killsLeft"] = nextNight["maxKills"]

    def cacheCandidates(self):
        self.cache['lastSpots'] = None
        self.cache['critical'] = nt.calcCandidateScores(
            self.navTree, self.gJack)

    def searchSpot(self, nodeIdx, hasClue=False):
        if hasClue:
            nt.searchSpotClue(self.navTree, nodeIdx)
        else:
            nt.searchSpotEmpty(self.navTree, nodeIdx)

        self.cacheCandidates()

    def getGameSate(self):
        return GameState.getDummyGameState(self)
