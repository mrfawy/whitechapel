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
    nav.add_node(1)

    gBoard=gJack
    nt.moveNormalStep(nav,gBoard, gJack, [1],[],1,[])
    assert len(nav.edges) == 2
    assert nav.has_edge(1, 2)
    assert nav.has_edge(1, 3)

def test_moveNormalStep2():
    #only extend from unexpanded nodes
    gJack: nx.Graph = nx.Graph()
    gJack.add_edge(1, 2)
    gJack.add_edge(1, 3)
    gJack.add_edge(2, 4)
    gJack.add_edge(2, 3)
    gJack.add_edge(3, 5)
    gJack.add_edge(4, 7)
    gJack.add_edge(5, 6)

    nav: nx.DiGraph = nt.create()
    nav.add_node(1)

    gBoard=gJack
    nt.moveNormalStep(nav,gBoard, gJack, [1],[],1,[])
    assert len(nav.nodes) == 3
    assert len(nav.edges) == 2
    assert nav.has_edge(1, 2)
    assert nav.has_edge(1, 3)

    nt.moveNormalStep(nav,gBoard, gJack, [1],[],2,[])
    assert len(nav.nodes) == 5
    assert len(nav.edges) == 6

    nt.searchSpotClue(nav, 3,[], 3,[1])
    assert len(nav.nodes) == 5
    assert len(nav.edges) == 4

    #only extend from non extended, don't go back
    nt.moveNormalStep(nav,gBoard, gJack, [1],[3],2,[])
    assert len(nav.nodes) == 7
    assert len(nav.edges) == 8

def test_moveCoachStep():
    gJack: nx.Graph = nx.Graph()

    gJack.add_edge(1, 2)
    gJack.add_edge(1, 3)
    gJack.add_edge(2, 4)
    gJack.add_edge(2, 3)
    gJack.add_edge(3, 5)

    nav: nx.DiGraph = nt.create()
    nav.add_node(1)
    gBoard=gJack
    nt.moveCoachStep(nav,gBoard, gJack, [1],[],1)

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
    nav.add_node(1)
    gBoard=gJack
    nt.moveNormalStep(nav,gBoard, gJack, [1],[],1,[])
    nt.moveNormalStep(nav,gBoard, gJack, [1],[],1,[])

    assert (nav.has_node(3) and nav.has_node(5))
    nt.searchSpotEmpty(nav, 3,[],[1])

    assert len(nav.edges) == 2
    assert len(nav.nodes) == 3
    assert not nav.has_node(3)
    assert not nav.has_node(5)


def test_clueEnd():
    gJack: nx.Graph = nx.Graph()
    gJack.add_edge(1, 2)
    gJack.add_edge(1, 3)
    gJack.add_edge(2, 4)
    gJack.add_edge(2, 3)
    gJack.add_edge(3, 5)

    nav: nx.DiGraph = nt.create()
    nav.add_node(1)

    gBoard=gJack
    nt.moveNormalStep(nav,gBoard, gJack, [1],[],1,[])
    nt.moveNormalStep(nav,gBoard, gJack, [1],[],1,[])

    assert len(nav.edges) == 6
    nt.searchSpotClue(nav, 5,[], 3,[1])
    assert len(nav.edges) == 1
    assert len(nav.nodes) == 2
    assert nav.has_edge(1, 5)

def test_clueMid():
    gJack: nx.Graph = nx.Graph()
    gJack.add_edge(1, 2)
    gJack.add_edge(1, 3)
    gJack.add_edge(2, 4)
    gJack.add_edge(2, 3)
    gJack.add_edge(3, 5)

    nav: nx.DiGraph = nt.create()
    nav.add_node(1)

    gBoard=gJack
    nt.moveNormalStep(nav,gBoard, gJack, [1],[],1,[])
    nt.moveNormalStep(nav,gBoard, gJack, [1],[],1,[])

    assert len(nav.edges) == 6
    assert len(nav.nodes) == 5
    nt.searchSpotClue(nav, 3,[], 2,[1])
    assert len(nav.edges) == 3
    assert len(nav.nodes) == 4
    assert nav.has_edge(1, 3)
    assert nav.has_edge(3, 2)
    assert nav.has_edge(3, 5)
