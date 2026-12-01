from components.graph.graph_facade import GraphFacade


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
    assert gf.dist(p1, p2) == 2


def test_every_game_shares_one_board_loaded_once():
    a, b = GraphFacade(), GraphFacade()
    assert a.board is b.board and a.jackGraph() is b.jackGraph()
    assert a.board.spotDistances is b.board.spotDistances  # derived once, then kept
