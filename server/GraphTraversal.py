from itertools import islice
import networkx as nx
from networkx.algorithms.flow import shortest_augmenting_path
from collections import deque


def isCrossing(g: nx.Graph, nodeIdx):
    return g.nodes[nodeIdx]['type'] == 'crossing'


def isSpot(g: nx.Graph, nodeIdx):
    return g.nodes[nodeIdx]['type'] == 'spot'


def findAlleyAdjacentSpots(g: nx.Graph, nodeIdx):
    res = []
    for alley in g.graph['alleys']:
        if nodeIdx in alley:
            res.extend(alley)
    res = list(set(res))
    if 'NA' in res:
        print("found NA values in Alleys, possible problems with graph definition!!")
    # sorted: set order varies between processes, which breaks seeded games
    res = sorted(r for r in res if r != nodeIdx and r != 'NA')
    return res


def findAdjacentSpots(g: nx.Graph, nodeIdx):
    q = deque()
    q.extend(list(nx.neighbors(g, nodeIdx)))
    visited = [nodeIdx]
    res = []
    while q:
        x = q.popleft()
        visited.append(x)
        if isCrossing(g, x):
            adj = list(nx.neighbors(g, x))
            for v in adj:
                if v not in visited:
                    q.append(v)
        else:
            res.append(x)
    return res


def getAdjacentSpotsFromCrossing(g: nx.Graph, crossId):
    # graph is both graph, used when police perform search/arrest
    if isCrossing(g, crossId):
        return [n for n in nx.neighbors(g, crossId) if isSpot(g, n)]

    else:
        return[]


def getAdjacentCrossingsFromCrossing(g: nx.Graph, crossId):
    # graph is police graph, used when police perform move
    if isCrossing(g, crossId):
        return [n for n in nx.neighbors(g, crossId) if isCrossing(g, n)]

    else:
        return[]


def allShortestPaths(g: nx.Graph, gJack: nx.Graph, gPolice: nx.Graph, source, target):
    # moving jack
    if not isCrossing(g, source) and not isCrossing(g, target):
        return nx.algorithms.all_shortest_paths(gJack, source, target)

    # moving police
    if isCrossing(g, source):
        if isCrossing(g, target):
            return nx.algorithms.all_shortest_paths(gPolice, source, target)
        # target is a spot -> change target to  nearest crossings
        else:
            adjCrossings = [v for v in list(
                nx.neighbors(g, target)) if isCrossing(g, v)]
            res = []
            for adjCrossing in adjCrossings:
                res.extend(nx.algorithms.all_shortest_paths(
                    gPolice, source, adjCrossing))
            return res


def allSimplePaths(g: nx.Graph, source, target, cutoff):

    return islice(nx.algorithms.shortest_simple_paths(g, source, target), cutoff)


def allPaths(g: nx.Graph, source, target, cutoff=None):
    return nx.algorithms.all_simple_paths(g, source, target, cutoff)


def shortestPath(g: nx.Graph, source, target):
    return nx.algorithms.shortest_path(g, source, target)


def shortestPathLen(g, source, target):
    return nx.algorithms.shortest_path_length(g, source, target)


def subGraphSpotView(gBoard: nx.Graph, spotList):
    return nx.subgraph_view(gBoard, filter_node=lambda v: isCrossing(gBoard, v) or v in spotList)


def minCuts(g: nx.Graph, source, target):
    nodes = list(nx.minimum_node_cut(
        g, source, target, flow_func=shortest_augmenting_path))
    return nodes


def nextClue(g: nx.DiGraph, source):
    return [v for v in nx.bfs_tree(g, source, depth_limit=1) if v != source]
