"""Game rules the phase tests don't pin down on their own (rulebook pages in
brackets; doc/rl-review.md Appendix A), played through the whole engine with
an entered setup so every position is known."""

import pytest
from pymitter import EventEmitter

from commands.game_commands import NightSetup
from commands.jack_commands import MoveJackNormal, ReportJackEscape, ReportJackMove
from commands.police_commands import MovePolice, PoliceActor, PoliceSearch
from components.graph.graph_facade import GraphFacade
from components.track.actor import Actor
from components.track.actor_type import ActorType
from components.track.tracking_facade import TrackingFacade
from events.game_events import NightAdvanced
from events.jack_events import JackKilled, JackMoved, JackPlaced, JackSelectedHideout
from events.police_events import PolicePlaced
from fsm.clues_and_suspicion import CluesAndSuspicion
from fsm.escape_the_night import EscapeTheNight
from fsm.game_fsm import GameFSM
from fsm.game_options import GameOptions
from fsm.hell import Hell
from fsm.hunting_the_monster import HuntingTheMonster
from fsm.level_config import LevelConfig
from game import Game
from tests.bounded import steps

ENTERED = GameOptions(setupEntered=True)
REPORTED = GameOptions(setupEntered=True, jackReported=True)


def act(game: Game, cmd):
    game.fsm.processCmd(cmd, game.trackingFacade.getActiveActor())


def options(game: Game) -> list:
    return game.fsm.getAvailableCommands(game.trackingFacade.getActiveActor())


def setupFor(game: Game, timeOfCrime: int = 1) -> NightSetup:
    hell: Hell = game.fsm.currentState
    prior = hell.priorPolice()
    hideout = game.graphFacade.getPossibleHideouts()[0] if hell.needsHideout() else None
    return NightSetup(
        police=prior or hell.policeCrossings()[:5],
        murders=hell.murderSpots()[: hell.murderCount()],
        timeOfCrime=timeOfCrime,
        hideout=hideout,
    )


def stayPut(game: Game):
    """Every officer stays where he is."""
    tf = game.trackingFacade
    for _ in steps():
        if not isinstance(game.fsm.currentState, HuntingTheMonster):
            break
        officer = PoliceActor(actorType=tf.getActiveActor().actorType)
        act(game, MovePolice(officer, tf.getPoliceLocation(officer)))


# ---------- Jack's moves ----------


@pytest.mark.parametrize("timeOfCrime", [1, 2, 3, 4, 5])
def test_the_time_of_the_crime_gives_jack_15_to_19_moves(timeOfCrime):  # G5 [13]
    game = Game(options=ENTERED)
    act(game, setupFor(game, timeOfCrime))
    assert game.trackingFacade.moveTracker.getMovesLeft() == 14 + timeOfCrime


def test_officers_on_every_crossing_around_jack_block_his_normal_moves():  # [15]
    ee = EventEmitter()
    gf = GraphFacade()
    tf = TrackingFacade(ee, gf)
    fsm = GameFSM(ee, tf, gf)
    # a spot whose surrounding crossings five officers can cover
    jack = next(
        s
        for s in gf.getAllSpots()
        if len({c for t in gf.getAdjSpots(s) for c in gf.getAllCrossings() if s in gf.adjSpots(c)}) <= 5
    )
    around = [c for c in gf.getAllCrossings() if jack in gf.adjSpots(c)]
    ee.emit(JackKilled.id, JackKilled(at=jack))
    ee.emit(JackSelectedHideout.id, JackSelectedHideout(at=gf.getPossibleHideouts()[0]))
    officers = [ActorType.police_1, ActorType.police_2, ActorType.police_3, ActorType.police_4, ActorType.police_5]
    for officer, crossing in zip(officers, around, strict=False):
        ee.emit(PolicePlaced.id, PolicePlaced(PoliceActor(actorType=officer), crossing))
    fsm.switchToState(EscapeTheNight(ee, tf, gf, LevelConfig(availableCoachMoves=0, availableAlleyMoves=0)))
    assert not any(isinstance(c, MoveJackNormal) for c in fsm.getAvailableCommands(Actor(actorType=ActorType.jack)))


# ---------- the police ----------


def test_an_officer_moved_out_of_turn_is_refused():  # [16]: officers move in turn
    game = Game(options=ENTERED)
    act(game, setupFor(game))
    act(game, next(c for c in options(game) if isinstance(c, MoveJackNormal)))
    tf = game.trackingFacade
    assert tf.getActiveActor().actorType == ActorType.police_1
    officer5 = PoliceActor(actorType=ActorType.police_5)
    before = tf.getPoliceLocation(officer5)
    first = options(game)[0]  # a legal move of officer 1
    act(game, MovePolice(officer5, first.to))
    assert tf.getPoliceLocation(officer5) == before
    assert isinstance(game.fsm.currentState, HuntingTheMonster)
    assert tf.getActiveActor().actorType == ActorType.police_1


# ---------- clues, nights and the hideout ----------


def test_a_clue_is_only_on_tonights_trail():  # [17]: clues are tonight's
    ee = EventEmitter()
    gf = GraphFacade()
    tf = TrackingFacade(ee, gf)
    start = gf.populateSpot("n83")
    step = gf.getAdjSpots(start)[0]
    ee.emit(JackPlaced.id, JackPlaced(start))  # tonight's murder
    ee.emit(JackMoved.id, JackMoved(step))
    assert tf.isClue(start) and tf.isClue(step)
    nextMurder = next(s for s in gf.getAllSpots() if s not in (start, step) and s not in gf.getAdjSpots(start))
    ee.emit(NightAdvanced.id, NightAdvanced(1))
    ee.emit(JackPlaced.id, JackPlaced(nextMurder))  # the next night starts at its own murder
    assert not tf.isClue(start) and not tf.isClue(step) and tf.isClue(nextMurder)


def test_the_public_record_starts_each_night_afresh_but_keeps_the_crime_scenes():  # [18]
    game = Game(options=REPORTED)
    first = setupFor(game)
    act(game, first)
    record = game.trackingFacade.publicRecord
    act(game, next(c for c in options(game) if isinstance(c, ReportJackMove)))
    stayPut(game)
    clue = True  # the first search finds a clue, the others nothing
    for _ in steps():
        if not isinstance(game.fsm.currentState, CluesAndSuspicion):
            break
        search = next(c for c in options(game) if isinstance(c, PoliceSearch))
        search.clue, clue = clue, False
        act(game, search)
    assert len(record.cluesTonight) == 1 and record.crimeScenesTonight == first.murders
    act(game, ReportJackEscape())
    act(game, setupFor(game))  # night 2
    assert record.cluesTonight == [] and record.emptyTonight == []
    assert first.murders[0] in record.crimeScenesEarlier
