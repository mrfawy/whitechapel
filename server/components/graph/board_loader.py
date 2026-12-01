"""The board, loaded from its files (board/), and the graphs derived from it:
Jack's (spots joined by a normal move) and the police's (crossings joined by
one police move)."""

import gzip
import json
import xml.etree.ElementTree as ET
from functools import cache
from pathlib import Path

import networkx as nx

from components.graph.board import Board
from components.graph.board_topology import findAdjacentSpots
from components.graph.node_type import NodeType

BOARD_DIR = Path(__file__).resolve().parents[2] / "board"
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
    # equavlent graph from police, no spots
    # for each spot(S) edge(u_i,s) connect u_i, u_j with an edge , remove spot(S) and all its edges
    pg = g.copy()
    spots = []
    for n in pg.nodes:
        if pg.nodes[n]["type"] == NodeType.spot:
            neighbors = list(nx.neighbors(pg, n))
            for i in range(len(neighbors) - 1):
                for j in range(i + 1, len(neighbors)):
                    pg.add_edge(neighbors[i], neighbors[j], weight=0)
            spots.append(n)
    pg.remove_nodes_from(spots)

    # now all crossings 2 steps away should be connected as well as it still count as one police move.
    # A crossing is two steps from itself (there and back), so this also joins every crossing
    # to itself: that self-loop is how an officer stays put, a move of 0 crossings (G1)
    twoStepEdges = []
    for n in pg.nodes:
        for u in list(nx.neighbors(pg, n)):
            for v in list(nx.neighbors(pg, u)):
                twoStepEdges.append((n, v))

    for u, v in twoStepEdges:
        pg.add_edge(u, v)

    for u, v in pg.edges:
        pg[u][v]["capacity"] = 1
        pg.edges[u, v]["points"] = []
    return pg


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
