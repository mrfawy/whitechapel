"""Board locations and actors compare by identity of what they name, and are
simply unequal to anything else (None included)."""

import operator

from whitechapel.env.components.graph.graph_facade import GraphFacade
from whitechapel.env.components.track.actor import Actor
from whitechapel.env.components.track.actor_type import ActorType
from whitechapel.env.testing.spots import neighbouringSpots


def test_a_location_is_equal_to_the_same_location_only():
    graphFacade = GraphFacade()
    spot = graphFacade.spot("n83")
    assert spot == graphFacade.spot("n83") and spot != neighbouringSpots(spot)[0]
    assert operator.ne(spot, None) and spot != "n83"  # __ne__ against None: the comparison is the point


def test_an_actor_is_equal_to_the_same_actor_only():
    jack = Actor(actorType=ActorType.jack)
    assert jack == Actor(actorType=ActorType.jack) and jack != Actor(actorType=ActorType.police_1)
    assert operator.ne(jack, None) and jack != ActorType.jack
