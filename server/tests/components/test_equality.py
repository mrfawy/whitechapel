"""Board locations and actors compare by identity of what they name, and are
simply unequal to anything else (None included)."""

from components.graph.graph_facade import GraphFacade
from components.track.actor import Actor
from components.track.actor_type import ActorType


def test_a_location_is_equal_to_the_same_location_only():
    gf = GraphFacade()
    spot = gf.populateSpot("n83")
    assert spot == gf.populateSpot("n83") and spot != gf.getAdjSpots(spot)[0]
    assert spot != None and spot != "n83"  # noqa: E711 (the comparison is the point)


def test_an_actor_is_equal_to_the_same_actor_only():
    jack = Actor(actorType=ActorType.jack)
    assert jack == Actor(actorType=ActorType.jack) and jack != Actor(actorType=ActorType.police_1)
    assert jack != None and jack != ActorType.jack  # noqa: E711
