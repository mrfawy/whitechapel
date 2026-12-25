"""The board's graphs as the loader derives them (env/components/graph/board_loader.py)."""

import json

import networkx as nx
import numpy as np
import pytest

from whitechapel.env.components.graph.board_loader import jackGraph, labelIds, loadBoard, loadGraph
from whitechapel.env.components.graph.board_node_kind import BoardNodeKind
from whitechapel.env.components.graph.board_topology import isCrossing

board = loadBoard()


def test_the_board_has_195_spots_and_234_crossings():
    g = board.g
    assert sum(1 for n in g.nodes if not isCrossing(g, n)) == 195
    assert sum(1 for n in g.nodes if isCrossing(g, n)) == 234


def test_jacks_graph_holds_the_spots_only():
    assert set(board.gJack.graph.nodes) == {n for n in board.g.nodes if not isCrossing(board.g, n)}


def test_the_police_graph_holds_the_crossings_only():
    assert set(board.gPolice.graph.nodes) == {n for n in board.g.nodes if isCrossing(board.g, n)}


def test_every_crossing_lets_an_officer_stay_put():  # rulebook p. 16: a move of 0 crossings
    pg = board.gPolice.graph
    assert sum(1 for n in pg.nodes if pg.has_edge(n, n)) == len(pg.nodes) == 234


def streetStep(c: str) -> set[str]:
    """The crossings one street step from crossing c: joined directly, or past any
    run of circles (officers ignore the numbered circles, rulebook p. 16)."""
    g = board.g
    found, seen, frontier = set(), {c}, [c]
    while frontier:
        n = frontier.pop()
        for m in g.neighbors(n):
            if m in seen:
                continue
            seen.add(m)
            if isCrossing(g, m):
                found.add(m)
            else:
                frontier.append(m)  # a circle: walk on past it
    return found


def test_one_police_move_goes_up_to_two_crossings_along_the_streets():  # rulebook p. 16
    pg = board.gPolice.graph
    for c in pg.nodes:
        reach = streetStep(c) | {w for m in streetStep(c) for w in streetStep(m)}
        assert reach | {c} == set(pg.neighbors(c))


def spotIds(*labels: str) -> list[str]:
    ids = labelIds(board.g)
    return [ids[s] for s in labels]


def test_two_streets_join_two_circles_with_no_crossing_between():  # the board: 26-28 and 45-47
    g = board.g
    direct = {frozenset(g.nodes[n]["label"] for n in e) for e in g.edges if not any(isCrossing(g, n) for n in e)}
    assert direct == {frozenset({"26", "28"}), frozenset({"45", "47"})}


def test_a_police_step_passes_both_circles_of_such_a_street():  # rulebook p. 16: circles are ignored
    # n61 is the crossing just below circle 28, n79 one beside circle 26: from one to the
    # other, a street runs past 28, then 26, and no crossing; so it is one step
    g = board.g
    s26, s28 = spotIds("26", "28")
    assert "n61" in g[s28] and "n79" in g[s26] and "n79" not in g[s28]
    assert board.gPolice.graph.has_edge("n61", "n79")


def test_police_cannot_block_jack_between_two_directly_joined_circles():  # rulebook p. 15
    spots = board.gJack.locations
    for a, b in [("26", "28"), ("45", "47")]:
        u, v = (spots[s].idx for s in spotIds(a, b))
        everyCrossing = frozenset(n for n in board.g.nodes if isCrossing(board.g, n))
        assert v in board.normalMoves(u, everyCrossing) and u in board.normalMoves(v, everyCrossing)


def test_every_spot_reaches_every_other():
    d = board.spotDistances
    offDiagonal = ~np.eye(len(d), dtype=bool)
    assert (d.diagonal() == 0).all() and (d[offDiagonal] > 0).all()
    assert board.longestPath == d.max() == 12


def test_a_board_whose_spots_are_not_all_joined_is_refused():
    g = nx.Graph()
    g.add_node("a", type=BoardNodeKind.spot)
    g.add_node("b", type=BoardNodeKind.spot)
    with pytest.raises(ValueError, match="not all joined"):
        jackGraph(g)


def test_jacks_graph_joins_spots_some_street_joins():
    jg = board.gJack.graph
    assert not any(jg.has_edge(s, s) for s in jg.nodes)
    for u, moves in enumerate(board.normalMovePaths):
        assert all(paths for _, paths in moves), f"spot {u}: a neighbour with no street to it"


def test_every_alley_names_spots_on_the_board():
    for alley in board.g.graph["alleys"]:
        assert all(spot in board.gJack.graph for spot in alley)


def test_an_alley_naming_an_unknown_spot_fails_at_load_time(tmp_path):
    alleys = tmp_path / "alley.json"
    alleys.write_text(json.dumps({"alleys": [["1", "no-such-spot"]]}))
    with pytest.raises(ValueError, match="no-such-spot"):
        loadGraph(alleyPath=alleys)


def test_the_loader_keeps_only_what_the_board_uses():
    g = board.g
    assert not {"label_id", "id_label"} & set(g.graph)  # the labels are mapped where they are read
    edge = next(iter(g.edges.values()))
    assert "capacity" not in edge and all(set(point) == {"x", "y"} for point in edge["points"])
    assert all("points" in e and not e["points"] for e in board.gJack.graph.edges.values())  # moves aren't drawn


def test_a_marked_node_loses_its_prefix():  # red spots and yellow crossings: an x or y before the label
    marked = [node for node in board.g.nodes.values() if node["marked"]]
    assert marked and not any(node["label"].startswith(("x", "y")) for node in marked)
