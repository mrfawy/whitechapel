import networkx as nx

from whitechapel.env.components.graph.board_loader import loadBoard
from whitechapel.env.components.graph.board_topology import isCrossing
from whitechapel.env.components.graph.graph_facade import GraphFacade


def test_getPossibleNormalMoves_NonBlocked():
    graphFacade = GraphFacade()
    jackLoc = graphFacade.spot("n83")
    policeLcations = []
    res = graphFacade.normalMoves(jackLoc, policeLcations)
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
    graphFacade = GraphFacade()
    jackLoc = graphFacade.spot("n83")
    policeLcations = [graphFacade.crossing("n74"), graphFacade.crossing("n77")]

    res = graphFacade.normalMoves(jackLoc, policeLcations)
    ids = [loc.id for loc in res]
    assert len(ids) == 1
    assert "n80" in ids


def test_getPossibleNormalMoves_BlockedAll():
    graphFacade = GraphFacade()
    jackLoc = graphFacade.spot("n83")
    policeLcations = [
        graphFacade.crossing("n74"),
        graphFacade.crossing("n77"),
        graphFacade.crossing("n81"),
    ]
    res = graphFacade.normalMoves(jackLoc, policeLcations)
    assert len(res) == 0


# from crossing n81, one police move reaches these (n81 itself: staying put, rulebook p. 16)
N81_MOVES = [
    "n81", "n74", "n70", "n72", "n64", "n61", "n58", "n60",
    "n65", "n56", "n77", "n79", "n78", "n76", "n73", "n67",
]  # fmt: skip


def test_an_officer_moves_up_to_two_crossings_or_stays_put():  # rulebook p. 16
    graphFacade = GraphFacade()
    at = graphFacade.crossing("n81")
    moves = graphFacade.policeMoves(at, [at])
    assert sorted(c.id for c in moves) == sorted(N81_MOVES)


def test_an_officer_cannot_move_onto_another_officers_crossing():
    graphFacade = GraphFacade()
    at = graphFacade.crossing("n81")
    others = [graphFacade.crossing(c) for c in ("n74", "n70", "n77", "n56")]
    moves = graphFacade.policeMoves(at, [at, *others])
    assert sorted(c.id for c in moves) == sorted(set(N81_MOVES) - {"n74", "n70", "n77", "n56"})


def test_a_coachs_first_leg_needs_a_second_leg():  # rulebook p. 19
    graphFacade = GraphFacade()
    for spot in graphFacade.spots():
        for leg in graphFacade.coachFirstLegs(spot):
            assert leg in graphFacade.neighbouringSpots(spot)
            assert graphFacade.coachSecondLegs(leg, spot), f"{spot.id} -> {leg.id}: no second leg"


def test_a_coachs_second_leg_does_not_come_back():
    graphFacade = GraphFacade()
    start = graphFacade.spot("n83")
    leg = graphFacade.coachFirstLegs(start)[0]
    assert start not in graphFacade.coachSecondLegs(leg, start)
    assert set(graphFacade.coachSecondLegs(leg, start)) == set(graphFacade.neighbouringSpots(leg)) - {start}


def test_getallSpots():
    graphFacade = GraphFacade()
    assert len(graphFacade.spots()) == 195


def test_adjSpots():
    graphFacade = GraphFacade()
    policeLoc = graphFacade.crossing("n151")
    res = graphFacade.spotsAround(policeLoc)
    expected = [graphFacade.spot(n) for n in ["n407", "n408", "n393"]]
    assert len(res) == len(expected)
    for e in res:
        assert e in expected


def test_dist():
    graphFacade = GraphFacade()
    p1 = graphFacade.spot("n83")
    p2 = graphFacade.spot("n40")
    assert graphFacade.spotDistance(p1, p2) == 2


def test_every_game_shares_one_board_loaded_once():
    a, b = GraphFacade(), GraphFacade()
    assert loadBoard() is loadBoard() and a.jackGraph() is b.jackGraph()
    assert loadBoard().spotDistances is loadBoard().spotDistances  # derived once, then kept


def test_the_facade_answers_from_the_board_in_the_graphs_order():
    # one source: the Board's facts by idx, the same as walking Jack's graph and the board itself
    graphFacade, jack, board = GraphFacade(), GraphFacade().jackGraph(), GraphFacade().boardGraph()
    for spot in graphFacade.spots()[::20]:
        assert [s.id for s in graphFacade.neighbouringSpots(spot)] == list(jack.neighbors(spot.id))
        lengths = nx.single_source_shortest_path_length(jack, spot.id)
        assert all(graphFacade.spotDistance(spot, other) == lengths[other.id] for other in graphFacade.spots())
    for crossing in graphFacade.crossings()[::20]:
        expected = [n for n in board.neighbors(crossing.id) if not isCrossing(board, n)]
        assert [s.id for s in graphFacade.spotsAround(crossing)] == expected
