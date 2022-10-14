import networkx as nx
from networkx.algorithms.shortest_paths.generic import shortest_path_length
from networkx.classes.digraph import DiGraph
import GraphLoader as gl
import GraphTraversal as gt
from treelib import Node, Tree
import Game as gg
import GameConfig as cfg


def create():
    g = nx.DiGraph()
    g.graph['hideouts'] = []
    g.graph['lastPivots'] = []
    return g


def addNewNode(navGraph: nx.DiGraph, node, gBoard: nx.Graph):
    if node not in navGraph.nodes:
        navGraph.add_node(node, **gBoard.nodes[node])

def nodetoIdx(g:nx.DiGraph,node):
    idx_v = list(g.nodes)
    v_idx = {}
    for i in range(len(idx_v)):
        v_idx[idx_v[i]] = i
    return v_idx[node]

def calcNumPathsAtKStepsArr(g: nx.DiGraph, u, k):
    # A Dynamic programming based function to count walks from u to v with k edges
    # REF:https://www.geeksforgeeks.org/count-possible-paths-source-destination-exactly-k-edges/

    # v is node name in g , idx is just the iterator for the DP loop
    idx_v = list(g.nodes)
    v_idx = {}
    for i in range(len(idx_v)):
        v_idx[idx_v[i]] = i
    V = len(idx_v)

    # Table to be filled up using DP.  The value count[i][j][e] will store count of possible walks # from i to j with exactly k edges
    count = [[[0 for k in range(k + 1)]
              for i in range(V)]
             for j in range(V)]

    for e in range(0, k + 1):
        for i in range(V):
            for j in range(V):
                # From base cases
                if (e == 0 and i == j):
                    count[i][j][e] = 1
                if (e == 1 and g.has_edge(idx_v[i], idx_v[j])):
                    count[i][j][e] = 1

                # Go to adjacent only when number of edges is more than 1
                if (e > 1):
                    for a in nx.neighbors(g, idx_v[i]):
                        count[i][j][e] += count[v_idx[a]][j][e - 1]
    return count, v_idx


def calcNumPathsAtKSteps(g: nx.DiGraph, u, k):
    count, v_idx = calcNumPathsAtKStepsArr(g, u, k)
    # return number of paths to each node v startting from u using k edges
    res = {}
    for n in g.nodes:
        res[n] = count[v_idx[u]][v_idx[n]][k]
    return res


def moveNormalStep(navGraph: nx.DiGraph, gBoard: nx.Graph, gJack: nx.Graph, kills, clues, k, policeList):
    policeLocations = set([p["node"] for p in policeList])
    for s in kills:
        dp = calcNumPathsAtKSteps(navGraph, s, k)
        extendFrom = [n for n, v in dp.items() if v >= 1]

        # hideouts are the last new nodes to be added after a normal move,since jack can't end with a special move
        hideouts = []
        validMoveExists = False
        for n in extendFrom:
            for m in list(nx.neighbors(gJack, n)):
                if m not in kills:
                    if not cfg.JACK_LOOP_TO_CLUE and m in clues:
                        continue

                        # jack can't cross police
                    subsetBoard = gt.subGraphSpotView(gBoard, [n, m])
                    for p in gt.allPaths(subsetBoard, n, m):
                        intermediateCrossings = set([
                            v for v in p if gt.isCrossing(gBoard, v)])

                        if not intermediateCrossings.intersection(policeLocations):
                            if m not in navGraph.nodes:
                                addNewNode(navGraph, m, gBoard)
                                hideouts.append(m)
                            validMoveExists = True
                            navGraph.add_edge(n, m)
                            break

        navGraph.graph['hideouts'] = hideouts
        return validMoveExists


def moveCoachStep(navGraph: nx.DiGraph, gBoard: nx.Graph, gJack: nx.Graph, kills, clues, k):
    #  coach doesn't make loops
    hideouts = []
    for kill in kills:
        dp = calcNumPathsAtKSteps(navGraph, kill, k)
        extendFrom = [n for n, v in dp.items() if v >= 1]
        validMoveExists = False
        for n in extendFrom:
            for next in list(nx.neighbors(gJack, n)):
                for target in list(nx.neighbors(gJack, next)):
                    if target != n and target != next and target not in kills:
                        if not cfg.JACK_LOOP_TO_CLUE and target in clues:
                            continue
                        if target not in navGraph.nodes:
                            hideouts.append(target)
                            addNewNode(navGraph, target, gBoard)
                        validMoveExists = True
                        navGraph.add_edge(n, target)

    navGraph.graph['hideouts'] = hideouts
    return validMoveExists


def moveAlleyStep(navGraph: nx.DiGraph, gBoard: nx.Graph, gJack: nx.Graph, kills, clues, k):
    hideouts = []
    for kill in kills:
        dp = calcNumPathsAtKSteps(navGraph, kill, k)
        extendFrom = [n for n, v in dp.items() if v >= 1]
        validMoveExists = False
        for n in extendFrom:
            nextMoves = gt.findAlleyAdjacentSpots(gJack, n)
            for m in nextMoves:
                if m not in navGraph.nodes:
                    hideouts.append(m)
                    addNewNode(navGraph, m, gBoard)
                validMoveExists = True
                navGraph.add_edge(n, m)

    navGraph.graph['hideouts'] = hideouts
    return validMoveExists


def calcNumPathsThroughRatio(navGraph: nx.DiGraph, k, startingfrom):
    perStartScores = {}
    for u in startingfrom:

        count, v_idx = calcNumPathsAtKStepsArr(navGraph, u, k)
        totalPathsofLengthK = 0
        for v in navGraph:
            if v != u:
                totalPathsofLengthK += count[v_idx[u]][v_idx[v]][k]
        if totalPathsofLengthK == 0:
            break

        for n in navGraph:
            if n != u and k >= 1 and nx.has_path(navGraph, u, n):
                l = gt.shortestPathLen(navGraph, u, n)
                incomingPaths = count[v_idx[u]][v_idx[n]][k]
                # no outgoing paths just count incoming paths
                outgoingPaths = 1
                if k-l >= 1:
                    outgoingPaths = 0
                    for v in navGraph:
                        if v != u:
                            outgoingPaths += count[v_idx[n]][v_idx[v]][k-l]
                # nodeThroughPathRatio = ( incomingPaths*outgoingPaths) / (totalPathsofLengthK)
                # nodeThroughPathRatio = ( outgoingPaths) / (totalPathsofLengthK)
                #  nodeThroughPathRatio = (incoming) / (totalPathsofLengthK)
                nodeThroughPathRatio = (
                    outgoingPaths*navGraph.degree(n)) / (totalPathsofLengthK)
                if n not in perStartScores:
                    perStartScores[n] = nodeThroughPathRatio
                else:
                    perStartScores[n] = perStartScores[n]+nodeThroughPathRatio
    return perStartScores


#convert into propablity as belief state
import numpy as np
def softmax(vec):
    exponential = np.exp(vec)
    probabilities = exponential / np.sum(exponential)
    return probabilities

def reweight(score):
    key=list()
    val=list()
    for v in score:
        key.append(v)
        val.append(score[v])
    prob=softmax(np.asarray(val))

    for i in range(len(key)):
        score[key[i]]=prob[i]
    return score

  


def calcCandidateScores(navGraph: nx.DiGraph, k, startingfrom, clues):


    if len(navGraph.nodes) == 0 or k < 1:
        return[]

    score={}
    for u in startingfrom:
        pathCount=calcNumPathsAtKSteps(navGraph,u,k)
        for v in navGraph.nodes:
            if v!=u:
                if v not in score:
                   score[v]=min(1,pathCount[v])
                else:
                    score[v]=min(1,score[v]+pathCount[v])
            

    reweight(score)

    #rewiegh by distance from nearest source
    distance={}
    for v in navGraph.nodes:
        for u in startingfrom:
            d=gt.shortestPathLen(navGraph,u,v)
            if v in distance:
                distance[v]=min(distance[v],d)
            else:
                distance[v]=d

    frontLineFactor=10
    for v in score:
        if distance[v]==k:
            score[v]=score[v]*frontLineFactor
    reweight(score)

    scores = [{"node": n, "score": s} for n, s in score.items()]
    scores = [x for x in scores if x["score"] > 0]
    return sorted(scores, key=lambda x: x['score'], reverse=True)


def calcFutureCandidateScores(navGrap: nx.DiGraph, gBoard: nx.Graph, gJack: nx.Graph, kills, clues, k, futureDeltaK=5):
    copy = navGrap.copy()
    res = []
    for i in range(1, futureDeltaK):
        moveNormalStep(copy, gBoard, gJack,
                       kills, clues, k+i-1, [])
        res.append(calcCandidateScores(copy, k+i, kills, clues))
    return res


def searchSpotEmpty(navGraph: nx.DiGraph, node):
    removeNodesEdges(navGraph, [node])
    navGraph.graph['lastPivots'] = [
        v for v in navGraph.graph['lastPivots'] if v != node]


def removeNodesEdges(navGraph: nx.DiGraph, nodes):
    edges = []
    for node in list(nodes):
        if navGraph.has_node(node):
            edges.extend(navGraph.in_edges(node))
            edges.extend(navGraph.out_edges(node))
    navGraph.remove_edges_from(edges)


def searchSpotClue(navGraph: nx.DiGraph, clueNode, kStep, kills):

    tobeRemoved = {}

    for kill in kills:
        dp = calcNumPathsAtKSteps(navGraph, kill, kStep)
        count, v_idx = calcNumPathsAtKStepsArr(navGraph, kill, kStep)
        for v in navGraph.nodes:
            if v not in kills and v != clueNode:
                pathExist = False
                for i in range(1, kStep+1):
                    # case kill -> clue -> anynode
                    if count[v_idx[kill]][v_idx[clueNode]][i] >= 1 and count[v_idx[clueNode]][v_idx[v]][kStep-i] >= 1:
                        pathExist = True
                    # case kill -> anynode -> clue
                    if count[v_idx[kill]][v_idx[v]][i] >= 1 and count[v_idx[v]][v_idx[clueNode]][kStep-i] >= 1:
                        pathExist = True
                if not pathExist:
                    if v in tobeRemoved:
                        tobeRemoved[v] = tobeRemoved[v]+1
                    else:
                        tobeRemoved[v] = 1

    removeList = [v for v, n in tobeRemoved.items() if n == len(kills)]
    # effectivly just removing edges around these nodes
    removeNodesEdges(navGraph, removeList)
    navGraph.graph['lastPivots'] = gt.nextClue(navGraph, clueNode)


def getPossibleHideouts(navGraph: nx.DiGraph):
    return navGraph.graph['hideouts']
