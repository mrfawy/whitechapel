import matplotlib.pyplot as plt
import matplotlib
import networkx as nx
from collections import deque
import os

from networkx.readwrite import graph6


def getLabels(g, nodes):
    return [g.graph['id_label'][v] for v in nodes]


def plot(g):
    labels = {}
    for v in g.nodes():
        labels[v] = g.nodes[v]['label'].strip()
        if not labels[v]:
            labels[v] = v

    node_shape = ["o" if g.nodes[x]['shape_type']
                  == 'ellipse' else "d" for x in g.nodes()]

    node_color = [nodeToColor(g, v) for v in g.nodes()]

    pos = {}
    for v in g.nodes():
        pos[v] = [float(g.nodes[v]['x'])*1.3, float(g.nodes[v]['y'])*-1.4]

    width = 80
    height = 50
    plt.figure(figsize=(width, height))
    nx.draw_networkx(g, pos=pos, labels=labels, node_color=node_color)
    plt.show()


def nodeToColor(g, nodeIdx):
    v = g.nodes[nodeIdx]
    if 'jack' in v:
        return "#FF78b4"
    elif v['type'] == "crossing":
        return "#808080"
    else:
        return "#1f78b4"


def nodeLabeltoIdx(g, label):
    return [x for x in g.nodes() if g.nodes[x]['label'] == label][0]


def nodeIdxtoLabel(g, nodeIdx):
    return g.nodes[nodeIdx]['label']


def isCrossing(g, nodeIdx):
    return g.nodes[nodeIdx]['type'] == 'crossing'

# alleys are list of mapped labels to nodeIds


def jackNextFromAlley(g, nodeIdx):
    res = []
    for alley in g.graph['alleys']:
        if nodeIdx in alley:
            res.extend(alley)
    res = list(set(res))
    res = [r for r in res if r != nodeIdx]
    return res


def jackNextFrom(g, nodeIdx):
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


def updateCandidatePaths(g, paths, isAlley=False, maxAllowedLoopLength=1):
    res = []
    for p in paths:
        nextNodes = jackNextFromAlley(
            g, p[-1]) if isAlley else jackNextFrom(g, p[-1])
        for v in nextNodes:
            candidatePath = p[:] + [v]
            if len(candidatePath)-len(set(candidatePath)) <= maxAllowedLoopLength:
                res.append(candidatePath)
    return res


# count top spots that could have been visited in candidate paths
def calcCriticalSpots(paths, clues, limit=1):
    res = {}
    for p in paths:
        for v in set(p):
            if v in res:
                res[v] = res[v]+1
            else:
                res[v] = 1
    res = {v: res[v] for v in res if v not in clues}
    res = dict(sorted(res.items(), key=lambda x: x[1], reverse=True))
    return res


def getCandidateLastSpots(paths):
    if paths:
        return list(set([p[-1] for p in paths]))
    else:
        return []


def searchSpot(nodeIdx, candidatePaths, hasClue=False):
    if hasClue:
        return [p for p in candidatePaths if nodeIdx in p]
    # rempve all paths that has nodeIdx
    else:
        return [p for p in candidatePaths if nodeIdx not in p]

# todo: use critical spots to sort search/arrest orders by priority


def findCandidateSearchSpotFromCrossing(g, crossingIdx, criticalSpots=None):
    return [n for n in list(nx.neighbors(g, crossingIdx)) if not isCrossing(g, n)]


def alleyNumToIds(g, alley):
    return [g.graph["label_id"][str(l)] for l in alley]


def loadGraph(graphPath="./board/board.graphml.gz", alleyPath="./board/alley.json"):
    g = nx.read_graphml(graphPath)
    g = g.to_undirected()
    for v in g.nodes():
        g.nodes[v]['type'] = 'crossing' if g.nodes[v]['shape_type'] == 'diamond' else 'spot'

    label_id = {}
    id_label = {}
    for v in g.nodes():
        if g.nodes[v]['label'].strip():
            label_id[g.nodes[v]['label']] = v
            id_label[v] = g.nodes[v]['label']

    g.graph['label_id'] = label_id
    g.graph['id_label'] = id_label

    import json
    with open(alleyPath) as f:
        alleys = json.load(f)['alleys']
        #g.graph['alleys']=[labelstoIds(label_id,alley) for alley in alleys]

    return g


def showInfo(g, paths, clues):
    os.system("clear")
    print("paths:")
    print([getLabels(g, p)for p in paths])

    print(f"# paths:{len(paths)}")
    print("last spots")
    print(getLabels(g, getCandidateLastSpots(paths)))
    print("-"*20)
    print(f"clues:{getLabels(g,clues)}")
    print(
        f"# criticalToSearch:{[(nodeIdxtoLabel(g,k),v) for k,v in calcCriticalSpots(paths,clues).items()]}")
    print("-"*20)


def CLI():
    g = loadGraph()

    for v in g.nodes():
        print({v: g.nodes[v]})
    plot(g)
    start = None
    paths = []
    clues = []

    POWER = True
    while POWER:
        showInfo(g, paths, clues)
        print("[1] set start")
        print("[n] move one step")
        print("[a] move an alley step")
        print("[c] move a coach step")
        print("[s] search spot")
        print("[S] smart crossing search")
        print("[q] quit")
        ch = input("Select choice?: ")
        if ch == '1':
            c = input("spot #: ")
            if int(c):
                start = nodeLabeltoIdx(g, c)
                paths.extend(updateCandidatePaths(g, [[start]]))
                if start not in clues:
                    clues.append(start)
        elif ch == 'n':
            paths = updateCandidatePaths(g, paths)
        elif ch == 'a':
            paths = updateCandidatePaths(g, paths, isAlley=True)
        elif ch == 'c':
            # 1 coach == 2 steps
            paths = updateCandidatePaths(g, paths)
            paths = updateCandidatePaths(g, paths)
        elif ch == 's':
            spNum = input("spot #: ")
            if int(spNum):
                spot = nodeLabeltoIdx(g, spNum)
                c = input(
                    "press[c] for clue found , enter nothing otherwise: ")
                if c == 'c':
                    if nodeLabeltoIdx(g, spNum) not in clues:
                        clues.append(nodeLabeltoIdx(g, spNum))
                        paths = searchSpot(spot, paths, hasClue=True)
                else:
                    paths = searchSpot(spot, paths, hasClue=False)

        elif ch == 'S':
            c = input("crossing #: ")
            if c in g.nodes():
                spots = findCandidateSearchSpotFromCrossing(g, c)
                for s in spots:
                    spot = nodeIdxtoLabel(g, s)
                    c = input(f"[c]clue found, [NA] in spot#{spot}?:")
                    if c == 'c':
                        paths = searchSpot(spot, paths, hasClue=True)
                    else:
                        paths = searchSpot(spot, paths, hasClue=False)
        elif ch == 'q':
            POWER = False


def graphJson(g: nx.Graph):
    nodes = [{"id": n, "type": g.nodes[n]['type'], "label":g.nodes[n]
              ['label'], "x":float(g.nodes[n]['x']), "y":float(g.nodes[n]['y'])} for n in g.nodes]
    edges = [{"source": u, "target": v} for (u, v) in g.edges]
    return {
        "nodes": nodes,
        "links": edges

    }
