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
from whitechapel.env.components.graph.board_node_kind import BoardNodeKind
from whitechapel.env.components.graph.board_topology import findAdjacentSpots

BOARD_DIR = Path(__file__).resolve().parents[2] / "board"  # env/board/: package data, installed with the code
BOARD_GRAPH = BOARD_DIR / "board.graphml.gz"
ALLEYS = BOARD_DIR / "alley.json"


MARKED_PREFIXES = ("x", "y")  # a marked node's label starts with one: a red spot, a yellow crossing
GRAPHML = {"y": "http://www.yworks.com/xml/graphml", "ns": "http://graphml.graphdrawing.org/xmlns"}


@cache
def loadBoard() -> Board:
    """The board, loaded once per process and shared: it never changes."""
    graph = loadGraph()
    return Board(graph, policeGraph(graph), jackGraph(graph))


def loadGraph(graphPath: Path = BOARD_GRAPH, alleyPath: Path = ALLEYS) -> nx.Graph:
    """The board as drawn: its spots and crossings, the streets between them (each
    with the points it is drawn through), and its alleys."""
    graph = nx.read_graphml(graphPath).to_undirected()
    markNodes(graph)
    attachEdgePaths(graph, readEdgePaths(graphPath))
    graph.graph["alleys"] = readAlleys(alleyPath, labelIds(graph))
    return graph


def markNodes(graph: nx.Graph) -> None:
    """Each node's type (a diamond is a crossing, the rest are spots) and whether
    it is marked; a marked node's label loses its prefix."""
    for node in graph.nodes.values():
        node["type"] = BoardNodeKind.crossing if node["shape_type"] == "diamond" else BoardNodeKind.spot
        node["marked"] = node["label"].startswith(MARKED_PREFIXES)
        if node["marked"]:
            node["label"] = node["label"][1:]


def labelIds(graph: nx.Graph) -> dict[str, str]:
    """Each labelled node's id, by its label (the spots' numbers)."""
    return {node["label"]: v for v, node in graph.nodes.items() if node["label"].strip()}


def readAlleys(path: Path, ids: dict[str, str]) -> list[list[str]]:
    """Each alley's spots as node ids, from their labels in the file; a label the
    board doesn't have is an error."""
    with open(path) as f:
        alleys = json.load(f)["alleys"]
    unknown = sorted({str(label) for alley in alleys for label in alley} - set(ids))
    if unknown:
        raise ValueError(f"{path}: alleys name spots the board doesn't have: {', '.join(unknown)}")
    return [[ids[str(label)] for label in alley] for alley in alleys]


def readEdgePaths(path: Path) -> dict[str, list[dict[str, str]]]:
    """Each edge's drawn points, by edge id (yEd's paths in the graphml file)."""
    with gzip.open(path) as f:
        graph = ET.parse(f).getroot().findall("ns:graph", GRAPHML)[0]
    paths = {}
    for edge in graph.findall("ns:edge", GRAPHML):
        drawn = edge.find(".//y:Path", GRAPHML)
        if drawn is None:
            raise ValueError(f"the board's edge {edge.get('id')} has no path")
        points = drawn.findall(".//y:Point", GRAPHML)
        paths[str(edge.get("id"))] = [{"x": str(p.get("x")), "y": str(p.get("y"))} for p in points]
    return paths


def attachEdgePaths(graph: nx.Graph, paths: dict[str, list[dict[str, str]]]) -> None:
    """Each street's drawn points on its edge, for the clients to draw."""
    for u, v in graph.edges:
        graph[u][v]["points"] = paths[graph[u][v]["id"]]


def policeGraph(board: nx.Graph) -> nx.Graph:
    """The police's graph: crossings joined where one police move goes (rulebook
    p. 16). An officer moves along the streets up to two crossings and ignores the
    numbered circles, so one street step joins two crossings through any run of
    circles. Mostly that run is one circle; at 26–28 and 45–47 a street joins two
    circles directly, with no crossing between, and a step passes both.

    Every crossing is also joined to itself: an officer may stay put (rulebook p. 16).

    The order of each crossing's neighbours is the order of its legal moves, which
    seeded games replay: it follows the board file's order."""
    police = board.copy()
    _eliminateCircles(police)
    _addSecondSteps(police)
    _undrawn(police)
    return police


def _eliminateCircles(police: nx.Graph) -> None:
    """One street step: remove the circles one at a time, joining each one's
    neighbours to each other first. A street through a run of circles then
    becomes one edge between the crossings at its ends, however long the run."""
    for spot in [n for n in police.nodes if police.nodes[n]["type"] == BoardNodeKind.spot]:
        neighbours = list(nx.neighbors(police, spot))
        police.add_edges_from(itertools.combinations(neighbours, 2))
        police.remove_node(spot)


def _addSecondSteps(police: nx.Graph) -> None:
    """Join every crossing to those two street steps away. A crossing is two steps
    from itself (there and back): that self-loop is how an officer stays put."""
    secondSteps = [(n, v) for n in police.nodes for u in nx.neighbors(police, n) for v in nx.neighbors(police, u)]
    police.add_edges_from(secondSteps)


def jackGraph(board: nx.Graph) -> nx.Graph:
    """Jack's graph: spots joined where one normal move goes, along the streets
    through crossings only (rulebook p. 15; whether police block the way is the
    Board's to judge, move by move). Every spot must reach every other.

    The order of each spot's neighbours is the order of its legal moves, which
    seeded games replay: each spot's in first-reached order, spot by spot in the
    board file's order."""
    jack = board.copy()
    spots = [n for n in jack.nodes if jack.nodes[n]["type"] == BoardNodeKind.spot]
    for spot in spots:
        jack.add_edges_from((spot, other) for other in findAdjacentSpots(board, spot))
    jack.remove_nodes_from(n for n in board.nodes if board.nodes[n]["type"] != BoardNodeKind.spot)
    if not nx.is_connected(jack):
        raise ValueError("the board's spots are not all joined by streets: Jack could not reach every spot")
    _undrawn(jack)
    return jack


def _undrawn(graph: nx.Graph) -> None:
    """A derived graph's edges have no drawing of their own: its moves aren't streets."""
    for u, v in graph.edges:
        graph[u][v]["points"] = []
