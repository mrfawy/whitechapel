"""The board's graphs and paths as JSON, for the web client."""

import networkx as nx

from whitechapel.env.components.graph.board_node_kind import BoardNodeKind


def graphJson(graph: nx.Graph, *, withPoints: bool = False) -> dict:
    """The graph's nodes and links; with `withPoints`, each link's drawn points
    (the board's lines), which only the board itself needs."""
    nodes = [
        {
            "id": node,
            "type": BoardNodeKind(graph.nodes[node]["type"]).value,
            "label": graph.nodes[node]["label"],
            "x": float(graph.nodes[node]["x"]),
            "y": float(graph.nodes[node]["y"]),
            "marked": graph.nodes[node]["marked"],
        }
        for node in graph.nodes
    ]
    links = [
        {"source": u, "target": v, "points": graph.edges[u, v]["points"] if withPoints else []}
        for (u, v) in graph.edges
    ]
    return {"nodes": nodes, "links": links, "path": []}  # the client reads an empty path


def pathJson(path: list[str]) -> list[dict[str, str]]:
    """A path as its steps."""
    return [{"source": u, "target": v} for u, v in nx.utils.pairwise(path)]
