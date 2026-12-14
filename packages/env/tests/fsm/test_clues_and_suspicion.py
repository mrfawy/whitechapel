"""Clues and Suspicion per the rulebook (p. 17; doc/rl-review.md G2, G3, S2)."""

import pytest

from packages.env.tests.engine_parts import EngineParts
from whitechapel.env.commands.police_commands import PoliceArrest, PoliceSearch
from whitechapel.env.components.graph.graph_facade import GraphFacade
from whitechapel.env.components.track.actor import Actor
from whitechapel.env.components.track.actor_type import OFFICERS, ActorType
from whitechapel.env.components.track.night_rules import NightRules
from whitechapel.env.events.emit import emit
from whitechapel.env.events.game_events import NightAdvanced
from whitechapel.env.events.jack_events import (
    ClueFound,
    EmptyFound,
    JackMoved,
    JackPlaced,
    JackSelectedHideout,
)
from whitechapel.env.events.police_events import ArrestFailed
from whitechapel.env.fsm.clues_and_suspicion import CluesAndSuspicion
from whitechapel.env.fsm.engine_witness import EngineWitness
from whitechapel.env.fsm.escape_the_night import EscapeTheNight
from whitechapel.env.fsm.game_end_state import GameEndState
from whitechapel.env.fsm.illegal_command_error import IllegalCommandError
from whitechapel.env.fsm.night import Night
from whitechapel.env.fsm.reported_witness import ReportedWitness
from whitechapel.env.testing.actors import activeActor

# police_1 on a crossing with 3 adjacent spots; the others on 2-spot crossings
CROSSINGS = ["n11", "n2", "n4", "n8", "n15"]


def cluesPhase(crossings=CROSSINGS, jackPath=("n406",)):
    """Police placed; Jack's path tonight = jackPath (last = current spot)."""
    engine = EngineParts.new()
    ee, gf, tf, s = engine.ee, engine.gf, engine.tf, engine.fsm
    engine.placeOfficers([gf.crossing(c) for c in crossings])
    emit(ee, NightAdvanced(1))
    emit(ee, JackSelectedHideout(at=gf.spot("n1")))
    emit(ee, JackPlaced(gf.spot(jackPath[0])))
    for spot in jackPath[1:]:
        emit(ee, JackMoved(gf.spot(spot)))
    events = []
    for e in (ClueFound, EmptyFound, ArrestFailed):
        ee.on(e.id, lambda ev, name=e.__name__: events.append((name, ev.at.id)))
    s.switchToState(CluesAndSuspicion(ee, tf, gf, Night(0, NightRules(coachMoves=1, alleyMoves=1)), EngineWitness(tf)))
    return ee, gf, tf, s, events


def cmd(kind, tf, gf, spotId):
    return kind(police=activeActor(tf), at=gf.spot(spotId))


def adj(gf, crossId):
    return [s.id for s in gf.spotsAround(gf.crossing(crossId))]


def test_first_decision_is_search_or_arrest_on_any_adjacent_spot():
    _, gf, tf, s, _ = cluesPhase()
    assert activeActor(tf).actorType == ActorType.police_1
    cmds = s.getAvailableCommands(activeActor(tf))
    spots = adj(gf, "n11")
    assert sorted(c.at.id for c in cmds if isinstance(c, PoliceSearch)) == sorted(spots)
    assert sorted(c.at.id for c in cmds if isinstance(c, PoliceArrest)) == sorted(spots)
    assert sorted(spot.id for spot in tf.activeSpots()) == sorted(spots)


def test_failed_arrest_ends_the_officers_action():
    _, gf, tf, s, events = cluesPhase()
    x = adj(gf, "n11")[0]
    s.processCmd(cmd(PoliceArrest, tf, gf, x), activeActor(tf))
    assert events == [("ArrestFailed", x)]
    assert activeActor(tf).actorType == ActorType.police_2


def test_arrest_on_jack_ends_the_game():
    jackSpot = adj(GraphFacade(), "n11")[1]
    _, gf, tf, s, _ = cluesPhase(jackPath=(jackSpot,))
    s.processCmd(cmd(PoliceArrest, tf, gf, jackSpot), activeActor(tf))
    assert isinstance(s.currentState, GameEndState)


def test_empty_search_continues_and_arrest_is_no_longer_allowed():
    _, gf, tf, s, events = cluesPhase()
    x, *rest = adj(gf, "n11")
    s.processCmd(cmd(PoliceSearch, tf, gf, x), activeActor(tf))
    assert events == [("EmptyFound", x)]
    assert activeActor(tf).actorType == ActorType.police_1  # same officer goes on
    cmds = s.getAvailableCommands(activeActor(tf))
    searches = [c for c in cmds if isinstance(c, PoliceSearch)]
    assert searches == cmds
    assert sorted(c.at.id for c in searches) == sorted(rest)
    # an arrest now is illegal
    with pytest.raises(IllegalCommandError):
        s.processCmd(cmd(PoliceArrest, tf, gf, rest[0]), activeActor(tf))
    assert activeActor(tf).actorType == ActorType.police_1
    assert len(events) == 1


def test_search_stops_at_the_first_clue():
    spots = adj(GraphFacade(), "n11")
    clue = spots[1]
    _, gf, tf, s, events = cluesPhase(jackPath=(clue, "n406"))  # Jack passed `clue` tonight
    s.processCmd(cmd(PoliceSearch, tf, gf, spots[0]), activeActor(tf))
    s.processCmd(cmd(PoliceSearch, tf, gf, clue), activeActor(tf))
    assert events == [("EmptyFound", spots[0]), ("ClueFound", clue)]
    assert activeActor(tf).actorType == ActorType.police_2  # action ended


def test_search_ends_when_no_spot_is_left():
    _, gf, tf, s, events = cluesPhase()
    for x in adj(gf, "n11"):
        assert activeActor(tf).actorType == ActorType.police_1
        s.processCmd(cmd(PoliceSearch, tf, gf, x), activeActor(tf))
    assert [e for e, _ in events] == ["EmptyFound"] * len(adj(gf, "n11"))
    assert activeActor(tf).actorType == ActorType.police_2


def test_search_on_a_non_adjacent_spot_is_rejected():  # S2
    _, gf, tf, s, events = cluesPhase()
    with pytest.raises(IllegalCommandError):
        s.processCmd(cmd(PoliceSearch, tf, gf, "n406"), activeActor(tf))
    assert events == []
    assert activeActor(tf).actorType == ActorType.police_1


def test_officer_without_adjacent_spots_is_skipped():
    crossings = ["n252", "n230", "n2", "n4", "n8"]  # n252 and n230 have no spots
    _, gf, tf, s, _ = cluesPhase(crossings=crossings)
    assert activeActor(tf).actorType == ActorType.police_3


def test_phase_ends_after_the_last_officer():
    _, gf, tf, s, _ = cluesPhase()
    for a in OFFICERS:
        assert activeActor(tf).actorType == a
        x = [c for c in s.getAvailableCommands(activeActor(tf)) if isinstance(c, PoliceArrest)][0]
        s.processCmd(x, activeActor(tf))
    assert isinstance(s.currentState, EscapeTheNight)


def test_the_witness_says_what_a_search_or_arrest_finds(gf, tf):
    officer, spot = Actor(actorType=ActorType.police_1), gf.spot("n83")
    reported = ReportedWitness()
    assert reported.found(PoliceSearch(officer, spot, clue=True)) is True
    assert reported.found(PoliceArrest(officer, spot, arrested=False)) is False
    assert reported.found(PoliceSearch(officer, spot)) is None  # the board hasn't said: the phase refuses it
    engine = EngineWitness(tf)  # no murder yet: no trail, nobody to arrest
    assert engine.found(PoliceSearch(officer, spot)) is False and engine.found(PoliceArrest(officer, spot)) is False
