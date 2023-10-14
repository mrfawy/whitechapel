from components.graph.GraphFacade import GraphFacade


def test_getPossibleNormalMoves_NonBlocked():
    gf = GraphFacade()
    jackLoc = gf.populateSpot("n83")
    policeLcations = []
    res = gf.getPossibleNormalMoves(jackLoc, policeLcations)
    ids = [l.id for l in res]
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
    jackLoc = gf.populateSpot("n83")
    policeLcations = [gf.populateCrossing("n74"), gf.populateCrossing("n77")]

    res = gf.getPossibleNormalMoves(jackLoc, policeLcations)
    ids = [l.id for l in res]
    assert len(ids) == 1
    assert "n80" in ids


def test_getPossibleNormalMoves_BlockedAll():
    gf = GraphFacade()
    jackLoc = gf.populateSpot("n83")
    policeLcations = [
        gf.populateCrossing("n74"),
        gf.populateCrossing("n77"),
        gf.populateCrossing("n81"),
    ]
    res = gf.getPossibleNormalMoves(jackLoc, policeLcations)
    print(f"xx:{res}")
    assert len(res) == 0


def test_getallSpots():
    gf = GraphFacade()
    assert len(gf.getAllSpots()) == 195
