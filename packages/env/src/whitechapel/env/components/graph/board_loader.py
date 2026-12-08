"""The board, loaded from its files (env/board/), and the graphs derived from it:
Jack's (spots joined by a normal move) and the police's (crossings joined by
one police move)."""

import gzip
import itertools
import json
import xml.etree.ElementTree as ET
from functools import cache
from pathlib import Path

import networkx as nx

from whitechapel.env.components.graph.board import Board
from whitechapel.env.components.graph.board_topology import findAdjacentSpots
from whitechapel.env.components.graph.node_type import NodeType

BOARD_DIR = Path(__file__).resolve().parents[2] / "board"  # env/board/: package data, installed with the code
BOARD_GRAPH = BOARD_DIR / "board.graphml.gz"
ALLEYS = BOARD_DIR / "alley.json"


@cache
def loadBoard() -> Board:
    """The board, loaded once per process and shared: it never changes."""
    g = loadGraph()
    return Board(g, calcPoliceGraph(g), calcJackGraph(g))


def loadGraph(graphPath=BOARD_GRAPH, alleyPath=ALLEYS):
    g = nx.read_graphml(graphPath)
    g = g.to_undirected()
    for v in g.nodes():
        g.nodes[v]["type"] = NodeType.crossing if g.nodes[v]["shape_type"] == "diamond" else NodeType.spot
        if g.nodes[v]["label"].startswith("x") or g.nodes[v]["label"].startswith("y"):
            g.nodes[v]["label"] = g.nodes[v]["label"][1:]
            g.nodes[v]["marked"] = True
        else:
            g.nodes[v]["marked"] = False

    edgePaths = readEdgePaths(graphPath)
    for u, v in g.edges:
        g[u][v]["capacity"] = 1
        g[u][v]["points"] = edgePaths[g[u][v]["id"]]["points"]
    label_id = {}
    id_label = {}
    for v in g.nodes():
        if g.nodes[v]["label"].strip():
            label_id[g.nodes[v]["label"]] = v
            id_label[v] = g.nodes[v]["label"]

    g.graph["label_id"] = label_id
    g.graph["id_label"] = id_label

    with open(alleyPath) as f:
        alleys = json.load(f)["alleys"]
    unknown = sorted({str(n) for alley in alleys for n in alley} - set(label_id))
    if unknown:
        raise ValueError(f"{alleyPath}: alleys name spots the board doesn't have: {', '.join(unknown)}")
    g.graph["alleys"] = [[label_id[str(n)] for n in alley] for alley in alleys]

    return g


def calcPoliceGraph(g: nx.Graph):
    """The police's graph: crossings joined where one police move goes (rulebook
    p. 16). An officer moves along the streets up to two crossings and ignores the
    numbered circles, so one street step joins two crossings through any run of
    circles. Mostly that run is one circle; at 26–28 and 45–47 a street joins two
    circles directly, with no crossing between, and a step passes both.

    Every crossing is also joined to itself: an officer may stay put (G1).

    The order of each crossing's neighbours is the order of its legal moves, which
    seeded games replay: it follows the board file's order."""
    pg = g.copy()
    _eliminateCircles(pg)
    _addSecondSteps(pg)
    for u, v in pg.edges:
        pg[u][v]["capacity"] = 1
        pg.edges[u, v]["points"] = []
    return pg


def _eliminateCircles(pg: nx.Graph):
    """One street step: remove the circles one at a time, joining each one's
    neighbours to each other first. A street through a run of circles then
    becomes one edge between the crossings at its ends, however long the run."""
    for spot in [n for n in pg.nodes if pg.nodes[n]["type"] == NodeType.spot]:
        neighbours = list(nx.neighbors(pg, spot))
        pg.add_edges_from(itertools.combinations(neighbours, 2))
        pg.remove_node(spot)


def _addSecondSteps(pg: nx.Graph):
    """Join every crossing to those two street steps away. A crossing is two steps
    from itself (there and back): that self-loop is how an officer stays put."""
    secondSteps = [(n, v) for n in pg.nodes for u in nx.neighbors(pg, n) for v in nx.neighbors(pg, u)]
    pg.add_edges_from(secondSteps)


def calcJackGraph(g: nx.Graph):
    # find adjacent spot nodes and connect them directly, remove all crossing
    pg = g.copy()

    crossings = []
    for n in pg.nodes:
        if pg.nodes[n]["type"] != NodeType.spot:
            crossings.append(n)
        else:
            for adj in findAdjacentSpots(pg, n):
                pg.add_edge(n, adj)

    pg.remove_nodes_from(crossings)
    if not nx.is_connected(pg):
        raise ValueError("the board's spots are not all joined by streets: Jack could not reach every spot")

    for u, v in pg.edges:
        pg[u][v]["capacity"] = 1
        pg.edges[u, v]["points"] = []
    return pg


def readEdgePaths(gzxmlFilePath):
    ns = {
        "y": "http://www.yworks.com/xml/graphml",
        "ns": "http://graphml.graphdrawing.org/xmlns",
    }

    with gzip.open(gzxmlFilePath) as f:
        tree = ET.parse(f)
        root = tree.getroot()
        graph = root.findall("ns:graph", ns)[0]
        edges = {}
        for edge in graph.findall("ns:edge", ns):
            id = edge.get("id")
            e = {}
            e["source"] = edge.get("source")
            e["target"] = edge.get("target")
            e["points"] = []
            path = edge.find(".//y:Path", ns)
            if path is None:
                raise ValueError(f"the board's edge {id} has no path")
            for point in path.findall(".//y:Point", ns):
                e["points"].append({"x": point.get("x"), "y": point.get("y")})

            edges[id] = e

    return edges
