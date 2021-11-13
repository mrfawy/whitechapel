import networkx as nx
from collections import deque
import GraphTraversal as gt
import GraphLoader as gl
from t import calcCriticalSpots
import GameState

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
        self.paths = []
        self.kills = []
        self.clues = []

        allmoves = ["V", "IV", "III", "II", "I"]
        allmoves.extend([str(i) for i in range(1, 16)])
        self.moves = [{"id": m, "type": "normal"
                       # , "searches": {
                       #     [
                       #               {'police': 'red',
                       #                'findings': [
                       #                    {
                       #                        'node': 'n15',
                       #                        'foundClue': True
                       #                    }
                       #                ]
                       #                },
                       #               {'police': 'blue',
                       #                'findings': [
                       #                    {
                       #                          'node': 'n15',
                       #                    }
                       #                ]
                       #                }
                       #               ]
                       # }

                       } for m in allmoves]

        self.moves[3]['type'] = 'start'
        self.moves[5]['type'] = 'coach'
        self.moves[6]['type'] = 'coach'
        self.moves[8]['type'] = 'alley'
        self.moves[9]['type'] = 'jack'

        self.currentNight = {
            "id": 1,
            "coachLeft": 3,
            "alleyLeft": 3,
            "killsLeft": 1,
            "moves": self.moves
        }
        self.nightSpecs = [
            {
                "id": 1,
                "maxKills": 1,
                "maxCoach": 3,
                "maxAlley": 2,
            },
            {
                "id": 2,
                "maxKills": 1,
                "maxCoach": 2,
                "maxAlley": 2,
            },
            {
                "id": 3,
                "maxKills": 2,
                "maxCoach": 2,
                "maxAlley": 1,
            },
            {
                "id": 4,
                "maxKills": 2,
                "maxCoach": 1,
                "maxAlley": 1,
            }

        ]

        self.cache = {}

    def getBoardGraph(self):
        return self.g

    def calcCandidatePaths(self, paths, isAlley=False, maxAllowedLoopLength=1):
        res = []
        for p in paths:
            start = p[-1]
            nextNodes = gt.findAlleyAdjacentSpots(
                self.gJack, start) if isAlley else gt.findAdjacentSpots(self.gJack, start)
            for v in nextNodes:
                candidatePath = p[:] + [v]
                if len(candidatePath)-len(set(candidatePath)) <= maxAllowedLoopLength:
                    res.append(candidatePath)
        return res

    def addKill(self, startIdx):
        self.paths.extend(self.calcCandidatePaths([[startIdx]]))
        if startIdx not in self.clues:
            self.kills.append(startIdx)
        self.cacheCandidates()

    def moveStep(self, isCoach=False, isAlley=False):
        if (isCoach):
            self.paths = self.calcCandidatePaths(self.paths)
            self.paths = self.calcCandidatePaths(self.paths)
        elif(isAlley):
            self.paths = self.calcCandidatePath(self.paths, isAlley=True)
        else:
            self.paths = self.calcCandidatePaths(self.paths)

        self.cacheCandidates()

    def advanceNight(self):
        if self.currentNight['id'] == len(self.nightSpecs):
            self.gameOver = True
        else:
            nextNight = next(
                (n for n in self.nightSpecs if n['id'] == self.currentNight['id']+1), None)

            if nextNight:
                self.clues = []
                self.kills = []
                self.currentNight["id"] = nextNight["id"]
                self.currentNight["coachLeft"] = nextNight["maxCoach"]
                self.currentNight["alleyLeft"] = nextNight["maxAlley"]
                self.currentNight["killsLeft"] = nextNight["maxKills"]

    def calcCandidateLastSpots(self):
        if self.paths:
            return list(set([p[-1] for p in self.paths]))
        else:
            return []

    # count top spots that could have been visited in candidate paths
    def calcCriticalSpots(self, limit=1):
        res = {}
        for p in self.paths:
            for v in set(p):
                if v in res:
                    res[v] = res[v]+1
                else:
                    res[v] = 1
        res = {v: res[v]
               for v in res if v not in self.clues and v not in self.kills}
        res = [{"node": i[0], "score":i[1]}
               for i in sorted(res.items(), key=lambda x: x[1], reverse=True)]
        return res

    def cacheCandidates(self):
        self.cache['lastSpots'] = self.calcCandidateLastSpots()
        self.cache['critical'] = self.calcCriticalSpots()

    def searchSpot(self, nodeIdx, hasClue=False):
        if hasClue:
            self.paths = [p for p in self.paths if nodeIdx in p]
            self.clues.append(nodeIdx)
        # rempve all paths that has nodeIdx
        else:
            self.paths = [p for p in self.paths if nodeIdx not in p]

        self.cacheCandidates()

    def getGameSate(self):
        return GameState.getDummyGameState(self)
