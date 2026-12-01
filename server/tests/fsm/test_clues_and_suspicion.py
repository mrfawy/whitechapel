"""Clues and Suspicion per the rulebook (p. 17; doc/rl-review.md G2, G3, S2)."""

from pymitter import EventEmitter

import fsm.clues_and_suspicion as clues
import fsm.escape_the_night as escape
from commands.police_commands import PoliceActor, PoliceArrest, PoliceSearch
from components.graph.graph_facade import GraphFacade
from components.track.actor import Actor
from components.track.actor_type import ActorType
from components.track.tracking_facade import TrackingFacade
from events.game_events import NightAdvanced
from events.jack_events import (
    ClueFound,
    EmptyFound,
    JackMoved,
    JackPlaced,
    JackSelectedHideout,
)
from events.police_events import ArrestFailed, PolicePlaced
from fsm.game_end_state import GameEndState
from fsm.game_fsm import GameFSM
from fsm.level_config import LevelConfig

OFFICERS = [
    ActorType.police_1,
    ActorType.police_2,
    ActorType.police_3,
    ActorType.police_4,
    ActorType.police_5,
]
# police_1 on a crossing with 3 adjacent spots; the others on 2-spot crossings
CROSSINGS = ["n11", "n2", "n4", "n8", "n15"]


def setup(crossings=CROSSINGS, jackPath=("n406",)):
    """Police placed; Jack's path tonight = jackPath (last = current spot)."""
    ee = EventEmitter()
    gf = GraphFacade()
    tf = TrackingFacade(ee, gf)
    for a, c in zip(OFFICERS, crossings, strict=False):
        ee.emit(PolicePlaced.id, PolicePlaced(PoliceActor(actorType=a), gf.populateCrossing(c)))
    ee.emit(NightAdvanced.id, NightAdvanced(1))
    ee.emit(JackSelectedHideout.id, JackSelectedHideout(at=gf.populateSpot("n1")))
    ee.emit(JackPlaced.id, JackPlaced(gf.populateSpot(jackPath[0])))
    for spot in jackPath[1:]:
        ee.emit(JackMoved.id, JackMoved(gf.populateSpot(spot)))
    events = []
    for e in (ClueFound, EmptyFound, ArrestFailed):
        ee.on(e.id, lambda ev, name=e.__name__: events.append((name, ev.at.id)))
    s = GameFSM(ee, tf, gf)
    s.switchToState(clues.CluesAndSuspicion(ee, tf, gf, LevelConfig(availableCoachMoves=1, availableAlleyMoves=1)))
    return ee, gf, tf, s, events


def active(tf):
    return Actor(actorType=tf.getActiveActor().actorType)


def cmd(kind, tf, gf, spotId):
    return kind(police=PoliceActor(actorType=tf.getActiveActor().actorType), at=gf.populateSpot(spotId))


def adj(gf, crossId):
    return [s.id for s in gf.adjSpots(gf.populateCrossing(crossId))]


def test_first_decision_is_search_or_arrest_on_any_adjacent_spot():
    _, gf, tf, s, _ = setup()
    assert tf.getActiveActor().actorType == ActorType.police_1
    cmds = s.getAvailableCommands(active(tf))
    spots = adj(gf, "n11")
    assert sorted(c.at.id for c in cmds if isinstance(c, PoliceSearch)) == sorted(spots)
    assert sorted(c.at.id for c in cmds if isinstance(c, PoliceArrest)) == sorted(spots)
    assert sorted(spot.id for spot in tf.getActiveSpots()) == sorted(spots)


def test_failed_arrest_ends_the_officers_action():
    _, gf, tf, s, events = setup()
    x = adj(gf, "n11")[0]
    s.processCmd(cmd(PoliceArrest, tf, gf, x), active(tf))
    assert events == [("ArrestFailed", x)]
    assert tf.getActiveActor().actorType == ActorType.police_2


def test_arrest_on_jack_ends_the_game():
    jackSpot = adj(GraphFacade(), "n11")[1]
    _, gf, tf, s, _ = setup(jackPath=(jackSpot,))
    s.processCmd(cmd(PoliceArrest, tf, gf, jackSpot), active(tf))
    assert isinstance(s.currentState, GameEndState)


def test_empty_search_continues_and_arrest_is_no_longer_allowed():
    _, gf, tf, s, events = setup()
    x, *rest = adj(gf, "n11")
    s.processCmd(cmd(PoliceSearch, tf, gf, x), active(tf))
    assert events == [("EmptyFound", x)]
    assert tf.getActiveActor().actorType == ActorType.police_1  # same officer goes on
    cmds = s.getAvailableCommands(active(tf))
    assert all(isinstance(c, PoliceSearch) for c in cmds)
    assert sorted(c.at.id for c in cmds) == sorted(rest)
    # an arrest now is illegal and ignored
    s.processCmd(cmd(PoliceArrest, tf, gf, rest[0]), active(tf))
    assert tf.getActiveActor().actorType == ActorType.police_1
    assert len(events) == 1


def test_search_stops_at_the_first_clue():
    spots = adj(GraphFacade(), "n11")
    clue = spots[1]
    _, gf, tf, s, events = setup(jackPath=(clue, "n406"))  # Jack passed `clue` tonight
    s.processCmd(cmd(PoliceSearch, tf, gf, spots[0]), active(tf))
    s.processCmd(cmd(PoliceSearch, tf, gf, clue), active(tf))
    assert events == [("EmptyFound", spots[0]), ("ClueFound", clue)]
    assert tf.getActiveActor().actorType == ActorType.police_2  # action ended


def test_search_ends_when_no_spot_is_left():
    _, gf, tf, s, events = setup()
    for x in adj(gf, "n11"):
        assert tf.getActiveActor().actorType == ActorType.police_1
        s.processCmd(cmd(PoliceSearch, tf, gf, x), active(tf))
    assert [e for e, _ in events] == ["EmptyFound"] * len(adj(gf, "n11"))
    assert tf.getActiveActor().actorType == ActorType.police_2


def test_search_on_a_non_adjacent_spot_is_rejected():  # S2
    _, gf, tf, s, events = setup()
    s.processCmd(cmd(PoliceSearch, tf, gf, "n406"), active(tf))
    assert events == []
    assert tf.getActiveActor().actorType == ActorType.police_1


def test_officer_without_adjacent_spots_is_skipped():
    crossings = ["n252", "n230", "n2", "n4", "n8"]  # n252 and n230 have no spots
    _, gf, tf, s, _ = setup(crossings=crossings)
    assert tf.getActiveActor().actorType == ActorType.police_3


def test_phase_ends_after_the_last_officer():
    _, gf, tf, s, _ = setup()
    for a in OFFICERS:
        assert tf.getActiveActor().actorType == a
        x = [c for c in s.getAvailableCommands(active(tf)) if isinstance(c, PoliceArrest)][0]
        s.processCmd(x, active(tf))
    assert isinstance(s.currentState, escape.EscapeTheNight)
