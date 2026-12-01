"""Clues and Suspicion per the rulebook (p. 17; doc/rl-review.md G2, G3, S2)."""

import pytest

from commands.police_commands import PoliceArrest, PoliceSearch
from components.graph.graph_facade import GraphFacade
from components.track.actor_type import OFFICERS, ActorType
from events.emit import emit
from events.game_events import NightAdvanced
from events.jack_events import (
    ClueFound,
    EmptyFound,
    JackMoved,
    JackPlaced,
    JackSelectedHideout,
)
from events.police_events import ArrestFailed
from fsm.clues_and_suspicion import CluesAndSuspicion
from fsm.escape_the_night import EscapeTheNight
from fsm.game_end_state import GameEndState
from fsm.illegal_command_error import IllegalCommandError
from fsm.level_config import LevelConfig
from tests.engine import Engine

# police_1 on a crossing with 3 adjacent spots; the others on 2-spot crossings
CROSSINGS = ["n11", "n2", "n4", "n8", "n15"]


def cluesPhase(crossings=CROSSINGS, jackPath=("n406",)):
    """Police placed; Jack's path tonight = jackPath (last = current spot)."""
    engine = Engine.new()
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
    s.switchToState(CluesAndSuspicion(ee, tf, gf, LevelConfig(availableCoachMoves=1, availableAlleyMoves=1)))
    return ee, gf, tf, s, events


def active(tf):
    return tf.getActiveActor()


def cmd(kind, tf, gf, spotId):
    return kind(police=tf.getActiveActor(), at=gf.spot(spotId))


def adj(gf, crossId):
    return [s.id for s in gf.adjSpots(gf.crossing(crossId))]


def test_first_decision_is_search_or_arrest_on_any_adjacent_spot():
    _, gf, tf, s, _ = cluesPhase()
    assert tf.getActiveActor().actorType == ActorType.police_1
    cmds = s.getAvailableCommands(active(tf))
    spots = adj(gf, "n11")
    assert sorted(c.at.id for c in cmds if isinstance(c, PoliceSearch)) == sorted(spots)
    assert sorted(c.at.id for c in cmds if isinstance(c, PoliceArrest)) == sorted(spots)
    assert sorted(spot.id for spot in tf.getActiveSpots()) == sorted(spots)


def test_failed_arrest_ends_the_officers_action():
    _, gf, tf, s, events = cluesPhase()
    x = adj(gf, "n11")[0]
    s.processCmd(cmd(PoliceArrest, tf, gf, x), active(tf))
    assert events == [("ArrestFailed", x)]
    assert tf.getActiveActor().actorType == ActorType.police_2


def test_arrest_on_jack_ends_the_game():
    jackSpot = adj(GraphFacade(), "n11")[1]
    _, gf, tf, s, _ = cluesPhase(jackPath=(jackSpot,))
    s.processCmd(cmd(PoliceArrest, tf, gf, jackSpot), active(tf))
    assert isinstance(s.currentState, GameEndState)


def test_empty_search_continues_and_arrest_is_no_longer_allowed():
    _, gf, tf, s, events = cluesPhase()
    x, *rest = adj(gf, "n11")
    s.processCmd(cmd(PoliceSearch, tf, gf, x), active(tf))
    assert events == [("EmptyFound", x)]
    assert tf.getActiveActor().actorType == ActorType.police_1  # same officer goes on
    cmds = s.getAvailableCommands(active(tf))
    searches = [c for c in cmds if isinstance(c, PoliceSearch)]
    assert searches == cmds
    assert sorted(c.at.id for c in searches) == sorted(rest)
    # an arrest now is illegal
    with pytest.raises(IllegalCommandError):
        s.processCmd(cmd(PoliceArrest, tf, gf, rest[0]), active(tf))
    assert tf.getActiveActor().actorType == ActorType.police_1
    assert len(events) == 1


def test_search_stops_at_the_first_clue():
    spots = adj(GraphFacade(), "n11")
    clue = spots[1]
    _, gf, tf, s, events = cluesPhase(jackPath=(clue, "n406"))  # Jack passed `clue` tonight
    s.processCmd(cmd(PoliceSearch, tf, gf, spots[0]), active(tf))
    s.processCmd(cmd(PoliceSearch, tf, gf, clue), active(tf))
    assert events == [("EmptyFound", spots[0]), ("ClueFound", clue)]
    assert tf.getActiveActor().actorType == ActorType.police_2  # action ended


def test_search_ends_when_no_spot_is_left():
    _, gf, tf, s, events = cluesPhase()
    for x in adj(gf, "n11"):
        assert tf.getActiveActor().actorType == ActorType.police_1
        s.processCmd(cmd(PoliceSearch, tf, gf, x), active(tf))
    assert [e for e, _ in events] == ["EmptyFound"] * len(adj(gf, "n11"))
    assert tf.getActiveActor().actorType == ActorType.police_2


def test_search_on_a_non_adjacent_spot_is_rejected():  # S2
    _, gf, tf, s, events = cluesPhase()
    with pytest.raises(IllegalCommandError):
        s.processCmd(cmd(PoliceSearch, tf, gf, "n406"), active(tf))
    assert events == []
    assert tf.getActiveActor().actorType == ActorType.police_1


def test_officer_without_adjacent_spots_is_skipped():
    crossings = ["n252", "n230", "n2", "n4", "n8"]  # n252 and n230 have no spots
    _, gf, tf, s, _ = cluesPhase(crossings=crossings)
    assert tf.getActiveActor().actorType == ActorType.police_3


def test_phase_ends_after_the_last_officer():
    _, gf, tf, s, _ = cluesPhase()
    for a in OFFICERS:
        assert tf.getActiveActor().actorType == a
        x = [c for c in s.getAvailableCommands(active(tf)) if isinstance(c, PoliceArrest)][0]
        s.processCmd(x, active(tf))
    assert isinstance(s.currentState, EscapeTheNight)
