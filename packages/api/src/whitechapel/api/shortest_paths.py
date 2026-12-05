import networkx as nx

from whitechapel.env.components.graph.board_topology import isCrossing


def allShortestPaths(g: nx.Graph, gJack: nx.Graph, gPolice: nx.Graph, source: str, target: str) -> list[list[str]]:
    """Every shortest path between two nodes of the board (g): spot to spot on
    Jack's graph, crossing to crossing on the police's, and crossing to spot as
    the paths to the crossings next to the spot. A spot to a crossing has none."""
    if not isCrossing(g, source) and not isCrossing(g, target):
        return list(nx.all_shortest_paths(gJack, source, target))
    if not isCrossing(g, source):
        return []  # a spot to a crossing: neither side moves that way
    if isCrossing(g, target):
        return list(nx.all_shortest_paths(gPolice, source, target))
    res = []
    for adjCrossing in [v for v in nx.neighbors(g, target) if isCrossing(g, v)]:
        res.extend(nx.all_shortest_paths(gPolice, source, adjCrossing))
    return res
