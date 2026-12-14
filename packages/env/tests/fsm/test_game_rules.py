"""Game rules the phase tests don't pin down on their own (rulebook pages in
brackets; doc/rl-review.md Appendix A), played through the whole engine with
an entered setup so every position is known."""

import pytest

from whitechapel.core.testing.bounded import steps
from whitechapel.core.testing.present import present
from whitechapel.env.commands.game_commands import NightSetup
from whitechapel.env.commands.jack_commands import MoveJackNormal, ReportJackEscape, ReportJackMove
from whitechapel.env.commands.police_commands import MovePolice, PoliceSearch
from whitechapel.env.components.track.actor import Actor
from whitechapel.env.components.track.actor_type import ActorType
from whitechapel.env.components.track.night_rules import NightRules
from whitechapel.env.events.emit import emit
from whitechapel.env.events.game_events import NightAdvanced
from whitechapel.env.events.jack_events import JackKilled, JackMoved, JackPlaced, JackSelectedHideout
from whitechapel.env.fsm.clues_and_suspicion import CluesAndSuspicion
from whitechapel.env.fsm.escape_the_night import EscapeTheNight
from whitechapel.env.fsm.game_options import GameOptions
from whitechapel.env.fsm.hell import Hell
from whitechapel.env.fsm.hunting_the_monster import HuntingTheMonster
from whitechapel.env.fsm.illegal_command_error import IllegalCommandError
from whitechapel.env.fsm.night import Night
from whitechapel.env.game import Game
from whitechapel.env.testing.actors import actingActor, activeActor

ENTERED = GameOptions(setupEntered=True)
REPORTED = GameOptions(setupEntered=True, jackReported=True)


def act(game: Game, cmd):
    game.fsm.processCmd(cmd, actingActor(game.trackingFacade))


def options(game: Game) -> list:
    return game.fsm.getAvailableCommands(actingActor(game.trackingFacade))


def setupFor(game: Game, timeOfCrime: int = 1) -> NightSetup:
    hell = game.fsm.currentState
    assert isinstance(hell, Hell)
    prior = hell.priorPolice()
    hideout = game.graphFacade.getPossibleHideouts()[0] if hell.needsHideout() else None
    return NightSetup(
        police=tuple(prior or hell.policeCrossings()[:5]),
        murders=tuple(hell.murderSpots()[: hell.murderCount()]),
        timeOfCrime=timeOfCrime,
        hideout=hideout,
    )


def stayPut(game: Game):
    """Every officer stays where he is."""
    tf = game.trackingFacade
    for _ in steps():
        if not isinstance(game.fsm.currentState, HuntingTheMonster):
            break
        officer = activeActor(tf)
        act(game, MovePolice(officer, present(tf.getPoliceLocation(officer))))


# ---------- Jack's moves ----------


@pytest.mark.parametrize("timeOfCrime", [1, 2, 3, 4, 5])
def test_the_time_of_the_crime_gives_jack_15_to_19_moves(timeOfCrime):  # G5 [13]
    game = Game(options=ENTERED)
    act(game, setupFor(game, timeOfCrime))
    assert game.trackingFacade.movesLeft() == 14 + timeOfCrime


def test_officers_on_every_crossing_around_jack_block_his_normal_moves(engine, ee, gf, tf, fsm):  # [15]
    # a spot whose surrounding crossings five officers can cover
    jack = next(
        s
        for s in gf.getAllSpots()
        if len({c for t in gf.getAdjSpots(s) for c in gf.getAllCrossings() if s in gf.adjSpots(c)}) <= 5
    )
    around = [c for c in gf.getAllCrossings() if jack in gf.adjSpots(c)]
    emit(ee, JackKilled(at=jack))
    emit(ee, JackSelectedHideout(at=gf.getPossibleHideouts()[0]))
    engine.placeOfficers(around)
    fsm.switchToState(EscapeTheNight(ee, tf, gf, Night(0, NightRules(coachMoves=0, alleyMoves=0))))
    assert not any(isinstance(c, MoveJackNormal) for c in fsm.getAvailableCommands(Actor(actorType=ActorType.jack)))


# ---------- the police ----------


def test_an_officer_moved_out_of_turn_is_refused():  # [16]: officers move in turn
    game = Game(options=ENTERED)
    act(game, setupFor(game))
    act(game, next(c for c in options(game) if isinstance(c, MoveJackNormal)))
    tf = game.trackingFacade
    assert activeActor(tf).actorType == ActorType.police_1
    officer5 = Actor(actorType=ActorType.police_5)
    before = tf.getPoliceLocation(officer5)
    first = options(game)[0]  # a legal move of officer 1
    with pytest.raises(IllegalCommandError):
        act(game, MovePolice(officer5, first.to))
    assert tf.getPoliceLocation(officer5) == before
    assert isinstance(game.fsm.currentState, HuntingTheMonster)
    assert activeActor(tf).actorType == ActorType.police_1


# ---------- clues, nights and the hideout ----------


def test_a_clue_is_only_on_tonights_trail(ee, gf, tf):  # [17]: clues are tonight's
    start = gf.spot("n83")
    step = gf.getAdjSpots(start)[0]
    emit(ee, JackPlaced(start))  # tonight's murder
    emit(ee, JackMoved(step))
    assert tf.isClue(start) and tf.isClue(step)
    nextMurder = next(s for s in gf.getAllSpots() if s not in (start, step) and s not in gf.getAdjSpots(start))
    emit(ee, NightAdvanced(1))
    emit(ee, JackPlaced(nextMurder))  # the next night starts at its own murder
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
    assert len(record.cluesTonight) == 1 and record.crimeScenesTonight == list(first.murders)
    act(game, ReportJackEscape())
    act(game, setupFor(game))  # night 2
    assert record.cluesTonight == [] and record.emptyTonight == []
    assert first.murders[0] in record.crimeScenesEarlier
