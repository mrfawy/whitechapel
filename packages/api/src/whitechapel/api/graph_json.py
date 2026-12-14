"""The board's graphs and paths as JSON, for the web client."""

import networkx as nx

from whitechapel.env.components.graph.board_node_kind import BoardNodeKind


def getGraphAsJson(g: nx.Graph, ignorePoints=True):
    nodes = [
        {
            "id": n,
            "type": BoardNodeKind(g.nodes[n]["type"]).value,
            "label": g.nodes[n]["label"],
            "x": float(g.nodes[n]["x"]),
            "y": float(g.nodes[n]["y"]),
            "marked": g.nodes[n]["marked"],
        }
        for n in g.nodes
    ]
    edges = [
        {
            "source": u,
            "target": v,
            "points": [] if ignorePoints else g.edges[u, v]["points"],
        }
        for (u, v) in g.edges
    ]
    path = []
    return {"nodes": nodes, "links": edges, "path": path}


def getPathAsJson(path):
    return [{"source": u, "target": v} for u, v in nx.utils.pairwise(path)]
