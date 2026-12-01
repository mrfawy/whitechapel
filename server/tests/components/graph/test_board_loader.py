"""The board's graphs as the loader derives them (components/graph/board_loader.py)."""

import json

import pytest

from components.graph.board_loader import loadBoard, loadGraph
from components.graph.board_topology import isCrossing

board = loadBoard()


def test_the_board_has_195_spots_and_234_crossings():
    g = board.g
    assert sum(1 for n in g.nodes if not isCrossing(g, n)) == 195
    assert sum(1 for n in g.nodes if isCrossing(g, n)) == 234


def test_jacks_graph_holds_the_spots_only():
    assert set(board.gJack.graph.nodes) == {n for n in board.g.nodes if not isCrossing(board.g, n)}


def test_the_police_graph_holds_the_crossings_only():
    assert set(board.gPolice.graph.nodes) == {n for n in board.g.nodes if isCrossing(board.g, n)}


def test_every_crossing_lets_an_officer_stay_put():  # G1: a move of 0 crossings
    pg = board.gPolice.graph
    assert sum(1 for n in pg.nodes if pg.has_edge(n, n)) == len(pg.nodes) == 234


def streetStep(c: str) -> set[str]:
    """The crossings one street away from crossing c: joined directly, or past a spot."""
    g = board.g
    near = {m for n in g.neighbors(c) for m in ([n] if isCrossing(g, n) else g.neighbors(n))}
    return {m for m in near if isCrossing(g, m) and m != c}


def test_one_police_move_goes_up_to_two_crossings_along_the_streets():  # rulebook p. 16
    pg = board.gPolice.graph
    for c in pg.nodes:
        reach = streetStep(c) | {w for m in streetStep(c) for w in streetStep(m)}
        assert reach | {c} <= set(pg.neighbors(c))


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
