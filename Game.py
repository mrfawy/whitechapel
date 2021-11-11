import networkx as nx
from collections import deque
import GraphTraversal as gt
import GraphLoader as gl
from t import calcCriticalSpots

# notes:
# coach count as 2 moves
# 3rd night : 1st move is consumed to move to second murder


class Game:
    def __init__(self, id, graph: nx.Graph) -> None:
        self.id = id
        self.g = graph
        self.gPolice = gl.calcPoliceGraph(self.g)
        self.gJack = gl.calcJackGraph(self.g)
        self.start = []
        self.paths = []
        self.clues = []

        self.cache = {}

    def getBoardGraph(self):
        return self.g

    def jackNextFrom(self, nodeIdx):
        q = deque()
        q.extend(list(nx.neighbors(self.g, nodeIdx)))

        visited = [nodeIdx]
        res = []
        while q:
            x = q.popleft()
            visited.append(x)
            if self.isCrossing(x):
                adj = list(nx.neighbors(self.g, x))
                for v in adj:
                    if v not in visited:
                        q.append(v)
            else:
                res.append(x)
        return res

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

    def addStartingSpot(self, startIdx):
        self.paths.extend(self.calcCandidatePaths([[startIdx]]))
        if startIdx not in self.clues:
            self.clues.append(startIdx)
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
        res = {v: res[v] for v in res if v not in self.clues}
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
