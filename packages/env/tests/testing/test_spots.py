import networkx as nx

from whitechapel.env.components.graph.graph_facade import GraphFacade
from whitechapel.env.testing.spots import neighbouringSpots, spotDistance


def test_two_spots_two_moves_apart_are_at_distance_two():
    graphFacade = GraphFacade()
    assert spotDistance(graphFacade.spot("n83"), graphFacade.spot("n40")) == 2


def test_the_spots_answer_from_the_board_in_jacks_graphs_order():
    graphFacade, jack = GraphFacade(), GraphFacade().jackGraph()
    for spot in graphFacade.spots()[::20]:
        assert [s.id for s in neighbouringSpots(spot)] == list(jack.neighbors(spot.id))
        lengths = nx.single_source_shortest_path_length(jack, spot.id)
        assert all(spotDistance(spot, other) == lengths[other.id] for other in graphFacade.spots())
