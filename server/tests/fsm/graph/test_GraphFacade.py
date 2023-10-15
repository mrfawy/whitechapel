from components.graph.GraphFacade import GraphFacade


def test_adjSpots():
    gf = GraphFacade()
    policeLoc = gf.gPolice.populatePoliceLoc("n151")
    res = gf.adjSpots(policeLoc)
    expected = [gf.gJack.populateJackLoc(n) for n in ["n407", "n408", "n393"]]
    assert len(res) == len(expected)
    for e in res:
        assert e in expected
