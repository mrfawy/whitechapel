import NavTree as nt
import networkx as nx


def test_create():
    g = nt.create()


def test_moveNormalStep():
    gJack: nx.Graph = nx.Graph()
    gJack.add_edge(1, 2)
    gJack.add_edge(1, 3)
    gJack.add_edge(3, 4)

    nav: nx.DiGraph = nt.create()
    nt.addKill(nav, 1)

    nt.moveNormalStep(nav, gJack, 0, [1])
    assert len(nav.edges) == 2
    assert nav.has_edge(1, 2)
    assert nav.has_edge(1, 3)


def test_moveCoachStep():
    gJack: nx.Graph = nx.Graph()

    gJack.add_edge(1, 2)
    gJack.add_edge(1, 3)
    gJack.add_edge(2, 4)
    gJack.add_edge(2, 3)
    gJack.add_edge(3, 5)

    nav: nx.DiGraph = nt.create()
    nt.addKill(nav, 1)
    nt.moveCoachStep(nav, gJack, 0, [1])

    assert len(nav.edges) == 4

    assert nav.has_edge(1, 2)
    assert nav.has_edge(1, 3)
    assert nav.has_edge(1, 4)
    assert nav.has_edge(1, 5)


def test_searchEmpty():
    gJack: nx.Graph = nx.Graph()
    gJack.add_edge(1, 2)
    gJack.add_edge(1, 3)
    gJack.add_edge(2, 4)
    gJack.add_edge(2, 3)
    gJack.add_edge(3, 5)

    nav: nx.DiGraph = nt.create()
    nt.addKill(nav, 1)
    nt.moveNormalStep(nav, gJack, 0, [1])
    nt.moveNormalStep(nav, gJack, 1, [1])

    assert (nav.has_node(3) and nav.has_node(5))
    nt.searchSpotEmpty(nav, 3)
    assert len(nav.edges) == 2
    assert not nav.has_node(3)
    assert nav.degree(5) == 0


def test_clueEnd():
    gJack: nx.Graph = nx.Graph()
    gJack.add_edge(1, 2)
    gJack.add_edge(1, 3)
    gJack.add_edge(2, 4)
    gJack.add_edge(2, 3)
    gJack.add_edge(3, 5)

    nav: nx.DiGraph = nt.create()
    nt.addKill(nav, 1)
    nt.moveNormalStep(nav, gJack, 0, [1])
    nt.moveNormalStep(nav, gJack, 1, [1])

    assert len(nav.edges) == 6
    nt.searchSpotClue(nav, 5, 2, [1], [])
    assert len(nav.edges) == 2
    assert nav.has_edge(1, 3)
    assert nav.has_edge(3, 5)
