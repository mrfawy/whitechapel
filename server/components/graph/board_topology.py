"""How the board's nodes connect: crossings, spots and the blocks of houses."""

from collections import deque

import networkx as nx

from components.graph.node_type import NodeType


def isCrossing(g: nx.Graph, nodeId: str) -> bool:
    return g.nodes[nodeId]["type"] == NodeType.crossing


def findAdjacentSpots(g: nx.Graph, nodeId: str) -> list[str]:
    """The spots reachable from a node through crossings only."""
    q = deque()
    q.extend(list(nx.neighbors(g, nodeId)))
    visited = [nodeId]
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


def findAlleyAdjacentSpots(g: nx.Graph, nodeId: str) -> list[str]:
    """The other circles on the perimeter of any block of houses the spot is on."""
    res = []
    for alley in g.graph["alleys"]:
        if nodeId in alley:
            res.extend(alley)
    res = list(set(res))
    if "NA" in res:
        print("found NA values in Alleys, possible problems with graph definition!!")
    # sorted: set order varies between processes, which breaks seeded games
    return sorted(r for r in res if r != nodeId and r != "NA")
