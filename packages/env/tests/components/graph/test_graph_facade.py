import networkx as nx

from whitechapel.env.components.graph.board_loader import loadBoard
from whitechapel.env.components.graph.board_topology import isCrossing
from whitechapel.env.components.graph.graph_facade import GraphFacade


def test_getPossibleNormalMoves_NonBlocked():
    gf = GraphFacade()
    jackLoc = gf.spot("n83")
    policeLcations = []
    res = gf.getPossibleNormalMoves(jackLoc, policeLcations)
    ids = [loc.id for loc in res]
    expected = [
        "n71",
        "n68",
        "n0",
        "n63",
        "n80",
        "n82",
        "n41",
        "n43",
    ]
    for i in ids:
        assert i in expected
    assert len(ids) == len(expected)


def test_getPossibleNormalMoves_Blocked():
    gf = GraphFacade()
    jackLoc = gf.spot("n83")
    policeLcations = [gf.crossing("n74"), gf.crossing("n77")]

    res = gf.getPossibleNormalMoves(jackLoc, policeLcations)
    ids = [loc.id for loc in res]
    assert len(ids) == 1
    assert "n80" in ids


def test_getPossibleNormalMoves_BlockedAll():
    gf = GraphFacade()
    jackLoc = gf.spot("n83")
    policeLcations = [
        gf.crossing("n74"),
        gf.crossing("n77"),
        gf.crossing("n81"),
    ]
    res = gf.getPossibleNormalMoves(jackLoc, policeLcations)
    assert len(res) == 0


# from crossing n81, one police move reaches these (n81 itself: staying put, G1)
N81_MOVES = [
    "n81", "n74", "n70", "n72", "n64", "n61", "n58", "n60",
    "n65", "n56", "n77", "n79", "n78", "n76", "n73", "n67",
]  # fmt: skip


def test_an_officer_moves_up_to_two_crossings_or_stays_put():  # rulebook p. 16
    gf = GraphFacade()
    at = gf.crossing("n81")
    moves = gf.getPossiblePoliceMoves(at, [at])
    assert sorted(c.id for c in moves) == sorted(N81_MOVES)


def test_an_officer_cannot_move_onto_another_officers_crossing():
    gf = GraphFacade()
    at = gf.crossing("n81")
    others = [gf.crossing(c) for c in ("n74", "n70", "n77", "n56")]
    moves = gf.getPossiblePoliceMoves(at, [at, *others])
    assert sorted(c.id for c in moves) == sorted(set(N81_MOVES) - {"n74", "n70", "n77", "n56"})


def test_a_coachs_first_leg_needs_a_second_leg():  # rulebook p. 19
    gf = GraphFacade()
    for spot in gf.getAllSpots():
        for leg in gf.coachFirstLegs(spot):
            assert leg in gf.getAdjSpots(spot)
            assert gf.coachSecondLegs(leg, spot), f"{spot.id} -> {leg.id}: no second leg"


def test_a_coachs_second_leg_does_not_come_back():
    gf = GraphFacade()
    start = gf.spot("n83")
    leg = gf.coachFirstLegs(start)[0]
    assert start not in gf.coachSecondLegs(leg, start)
    assert set(gf.coachSecondLegs(leg, start)) == set(gf.getAdjSpots(leg)) - {start}


def test_getallSpots():
    gf = GraphFacade()
    assert len(gf.getAllSpots()) == 195


def test_adjSpots():
    gf = GraphFacade()
    policeLoc = gf.crossing("n151")
    res = gf.adjSpots(policeLoc)
    expected = [gf.spot(n) for n in ["n407", "n408", "n393"]]
    assert len(res) == len(expected)
    for e in res:
        assert e in expected


def test_dist():
    gf = GraphFacade()
    p1 = gf.spot("n83")
    p2 = gf.spot("n40")
    assert gf.spotDistance(p1, p2) == 2


def test_every_game_shares_one_board_loaded_once():
    a, b = GraphFacade(), GraphFacade()
    assert loadBoard() is loadBoard() and a.jackGraph() is b.jackGraph()
    assert loadBoard().spotDistances is loadBoard().spotDistances  # derived once, then kept


def test_the_facade_answers_from_the_board_in_the_graphs_order():
    # one source: the Board's facts by idx, the same as walking Jack's graph and the board itself
    gf, jack, board = GraphFacade(), GraphFacade().jackGraph(), GraphFacade().boardGraph()
    for spot in gf.getAllSpots()[::20]:
        assert [s.id for s in gf.getAdjSpots(spot)] == list(jack.neighbors(spot.id))
        lengths = nx.single_source_shortest_path_length(jack, spot.id)
        assert all(gf.spotDistance(spot, other) == lengths[other.id] for other in gf.getAllSpots())
    for crossing in gf.getAllCrossings()[::20]:
        expected = [n for n in board.neighbors(crossing.id) if not isCrossing(board, n)]
        assert [s.id for s in gf.adjSpots(crossing)] == expected
