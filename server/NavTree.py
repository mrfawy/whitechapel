import networkx as nx
from networkx.algorithms.shortest_paths.generic import shortest_path_length
from networkx.classes.digraph import DiGraph
import GraphLoader as gl
import GraphTraversal as gt
from treelib import Node, Tree


def create():
    return nx.DiGraph()


def calcNumPathsAtKSteps(g: nx.DiGraph, u, k):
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

    # return number of paths to each node v startting from u using k edges
    res = {}
    for n in g.nodes:
        res[n] = count[v_idx[u]][v_idx[n]][k]
    return res


def moveNormalStep(navGraph: nx.DiGraph, gJack: nx.Graph):
    for n in list(navGraph.nodes):
        # extend only from leaves
        if navGraph.out_degree(n) == 0:
            for m in list(nx.neighbors(gJack, n)):
                navGraph.add_edge(n, m)
                # navGraph.add_edge(m, n)


def moveCoachStep(navGraph: nx.DiGraph, gJack: nx.Graph):
    #  coach doesn't make loops
    targetSet = []
    for n in list(navGraph.nodes):
        for next in list(nx.neighbors(gJack, n)):
            for target in list(nx.neighbors(gJack, next)):
                if target != n and target != next:
                    targetSet.append(target)

    for target in set(targetSet):
        navGraph.add_edge(n, target)
        navGraph.add_edge(target, n)


def moveAlleyStep(navGraph: nx.DiGraph, gJack: nx.Graph):
    for n in list(navGraph.nodes):
        nextMoves = gt.findAlleyAdjacentSpots(gJack, n)
        for m in nextMoves:
            navGraph.add_edge(n, m)
            navGraph.add_edge(m, n)


def calcCandidateScores(navGraph: nx.DiGraph, k, startingfrom):
    # starting from could be a list of 2 kills for  night 3, typically it's just one kill
    # accumlate all paths starting from any kill
    perStartScores = {}
    for u in startingfrom:
        for k, v in calcNumPathsAtKSteps(navGraph, u, k).items():
            if k not in perStartScores:
                perStartScores[k] = v
            else:
                perStartScores[k] = perStartScores[k]+v

    scores = [{"node": n, "score": s} for n, s in perStartScores.items()]
    scores = [x for x in scores if x["score"] > 0]
    return sorted(scores, key=lambda x: x['score'], reverse=True)


def calcFutureCandidateScores(navGrap: nx.DiGraph, gJack: nx.Graph, currentK,  startingfrom, futureDeltaK=5):
    copy = navGrap.copy()
    res = []
    for i in range(1, futureDeltaK):
        moveNormalStep(copy, gJack)
        res.append(calcCandidateScores(copy, currentK+i, startingfrom))
    return res


def searchSpotEmpty(navGraph: nx.DiGraph, node):
    if navGraph.has_node(node):
        navGraph.remove_node(node)


def searchSpotClue(navGraph: nx.DiGraph, node, kStep, kills, clues):
    # todo: right now no idea how to effieciently take advantage of this info
    # possiply check other nodes scores at step K and remove those who were not predecessors?!

    toBeKept = []
    toBeKept.extend(kills)
    toBeKept.extend(clues)
    toBeKept.extend(node)
    toBeKept = set(toBeKept)
    # for now a smaller brute force : if a node has no paths from source that goes through input clue node
    # this path length must be between the shortest kill->clue and kill->x , if not schedule it for removal

    shortestPathtoClue = 100  # in reality max moves is 20
    for source in kills:
        l = nx.shortest_path_length(navGraph, source, node)
        if(l < shortestPathtoClue):
            shortestPathtoClue = l

    for source in kills:
        for t in navGraph.nodes:
            for path in nx.all_simple_paths(navGraph, source, t, cutoff=kStep):
                if len(path) >= shortestPathtoClue and node in path:
                    toBeKept = toBeKept.union(set(path))

    tobeRemoved = set(navGraph.nodes).difference(toBeKept)
    navGraph.remove_nodes_from(tobeRemoved)


def getPossibleHideouts(navGraph: nx.DiGraph):
    #  hideout is simply a leaf
    res = []
    for n in list(navGraph.nodes):
        if navGraph.out_degree(n) == 0:
            res.append(n)
    return res


def printGraph(g, name):
    import matplotlib.pyplot as plt
    nx.draw(g, with_labels=True)  # networkx draw()
    plt.savefig(name+".png")
