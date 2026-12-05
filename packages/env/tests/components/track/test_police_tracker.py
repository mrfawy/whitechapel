"""PoliceTracker: where each officer stands."""

from pymitter import EventEmitter

from whitechapel.env.components.graph.graph_facade import GraphFacade
from whitechapel.env.components.track.actor import Actor
from whitechapel.env.components.track.actor_type import ActorType
from whitechapel.env.components.track.police_tracker import PoliceTracker
from whitechapel.env.events.emit import emit
from whitechapel.env.events.police_events import PoliceMoved, PolicePlaced

gf = GraphFacade()
ONE, TWO = Actor(actorType=ActorType.police_1), Actor(actorType=ActorType.police_2)


def test_no_officer_before_the_setup():
    pt = PoliceTracker(EventEmitter())
    assert pt.getAllPoliceLocations() == [] and pt.getPoliceLoc(ActorType.police_1) is None


def test_placed_officers_stand_on_their_crossings():
    ee = EventEmitter()
    pt = PoliceTracker(ee)
    emit(ee, PolicePlaced(ONE, gf.crossing("n81")))
    emit(ee, PolicePlaced(TWO, gf.crossing("n74")))
    assert pt.getPoliceLoc(ActorType.police_1) == gf.crossing("n81")
    assert pt.positions() == {ActorType.police_1: gf.crossing("n81"), ActorType.police_2: gf.crossing("n74")}
    assert pt.getAllPoliceLocations() == [gf.crossing("n81"), gf.crossing("n74")]


def test_a_move_takes_only_that_officer_along():
    ee = EventEmitter()
    pt = PoliceTracker(ee)
    emit(ee, PolicePlaced(ONE, gf.crossing("n81")))
    emit(ee, PolicePlaced(TWO, gf.crossing("n74")))
    emit(ee, PoliceMoved(ONE, gf.crossing("n70")))
    assert pt.positions() == {ActorType.police_1: gf.crossing("n70"), ActorType.police_2: gf.crossing("n74")}


def test_positions_are_a_copy():
    ee = EventEmitter()
    pt = PoliceTracker(ee)
    emit(ee, PolicePlaced(ONE, gf.crossing("n81")))
    pt.positions().clear()
    assert pt.getPoliceLoc(ActorType.police_1) == gf.crossing("n81")
