"""PublicRecordTracker: what everyone at the table has seen (rulebook p. 18)."""

from pymitter import EventEmitter

from whitechapel.env.components.graph.graph_facade import GraphFacade
from whitechapel.env.components.track.actor import Actor
from whitechapel.env.components.track.actor_type import ActorType
from whitechapel.env.components.track.public_record_tracker import PublicRecordTracker
from whitechapel.env.events.emit import emit
from whitechapel.env.events.game_events import NightAdvanced
from whitechapel.env.events.jack_events import ClueFound, EmptyFound, JackKilled
from whitechapel.env.events.police_events import ArrestFailed

graphFacade = GraphFacade()
A, B, C, D = (graphFacade.spot(s) for s in ("n83", "n71", "n68", "n0"))
OFFICER = Actor(actorType=ActorType.police_1)


def record() -> tuple[EventEmitter, PublicRecordTracker]:
    events = EventEmitter()
    return events, PublicRecordTracker(events)


def test_the_record_starts_empty():
    _, pr = record()
    assert pr.crimeScenesEarlier == pr.crimeScenesTonight == pr.cluesTonight == []
    assert pr.emptyTonight == pr.failedArrestsTonight == []


def test_tonights_marks_are_recorded():
    events, pr = record()
    emit(events, JackKilled(A))
    emit(events, ClueFound(B))
    emit(events, EmptyFound(C))
    emit(events, ArrestFailed(OFFICER, D))
    assert pr.crimeScenesTonight == [A] and pr.cluesTonight == [B]
    assert pr.emptyTonight == [C] and pr.failedArrestsTonight == [D]


def test_a_new_night_clears_tonights_marks_and_keeps_the_crime_scenes():
    events, pr = record()
    emit(events, JackKilled(A))
    emit(events, ClueFound(B))
    emit(events, EmptyFound(C))
    emit(events, ArrestFailed(OFFICER, D))
    emit(events, NightAdvanced(1))
    assert pr.crimeScenesEarlier == [A]
    assert pr.crimeScenesTonight == pr.cluesTonight == pr.emptyTonight == pr.failedArrestsTonight == []
    emit(events, JackKilled(B))
    emit(events, NightAdvanced(2))
    assert pr.crimeScenesEarlier == [A, B]


def test_both_crime_scenes_of_the_double_event_are_tonights():  # rulebook p. 21
    events, pr = record()
    emit(events, JackKilled(A))
    emit(events, JackKilled(B))
    assert pr.crimeScenesTonight == [A, B]
