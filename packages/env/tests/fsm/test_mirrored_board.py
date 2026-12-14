"""Driving the engine from a physical board (doc/rl-review.md R12, GameMode):
an entered setup, and a reported Jack whose position the engine never knows."""

import random

import numpy as np
import pytest

from whitechapel.core.testing.bounded import steps
from whitechapel.core.testing.present import present
from whitechapel.env.commands.game_commands import NightSetup
from whitechapel.env.commands.jack_commands import MoveJackNormal, ReportJackEscape, ReportJackMove, ReportJackStuck
from whitechapel.env.commands.police_commands import MovePolice, PoliceArrest, PoliceSearch
from whitechapel.env.components.track.move_kind import MoveKind
from whitechapel.env.engine import Engine
from whitechapel.env.events.emit import emit
from whitechapel.env.events.jack_events import JackMoved
from whitechapel.env.fsm.clues_and_suspicion import CluesAndSuspicion
from whitechapel.env.fsm.escape_the_night import EscapeTheNight
from whitechapel.env.fsm.game_end import GameEnd
from whitechapel.env.fsm.game_mode import GameMode
from whitechapel.env.fsm.hell import Hell
from whitechapel.env.fsm.hunting_the_monster import HuntingTheMonster
from whitechapel.env.fsm.illegal_command_error import IllegalCommandError
from whitechapel.env.fsm.turn_phase import TurnPhase
from whitechapel.env.rl.encoding import Encoding
from whitechapel.env.rl.side import Side
from whitechapel.env.testing.actors import actingActor, activeActor

ENTERED = GameMode.enteredSetup
REPORTED = GameMode.reportedJack


def act(game: Engine, cmd):
    game.fsm.processCmd(cmd, actingActor(game.trackingFacade))


def setupFor(game: Engine, *, timeOfCrime: int = 3, hideout: bool = True) -> NightSetup:
    """A legal setup for the night the game waits on."""
    hell = game.fsm.currentState
    assert isinstance(hell, Hell)
    murders = hell.murderSpots()[: hell.murderCount()]
    prior = hell.priorPolice()
    police = prior if prior else hell.policeCrossings()[:5]
    home = game.graphFacade.getPossibleHideouts()[0] if hideout and hell.needsHideout() else None
    return NightSetup(police=tuple(police), murders=tuple(murders), timeOfCrime=timeOfCrime, hideout=home)


def playPoliceTurn(game: Engine, *, clue: bool = False):
    """Every officer stays put and searches (with a reported Jack: the given result)."""
    tf = game.trackingFacade
    for _ in steps():
        if game.phase() is not TurnPhase.policeMove:
            break
        here = present(tf.getPoliceLocation(activeActor(tf)))
        act(game, MovePolice(activeActor(tf), here))
    for _ in steps():
        if game.phase() not in (TurnPhase.policeClues, TurnPhase.policeSearching):
            break
        cmd = next(c for c in game.fsm.getAvailableCommands(activeActor(tf)) if isinstance(c, PoliceSearch))
        if game.mode.jackReported:
            cmd.clue = clue
        act(game, cmd)


# ---------- an entered setup ----------


def test_an_entered_setup_waits_for_the_nights_setup():
    game = Engine(mode=ENTERED)
    assert isinstance(game.fsm.currentState, Hell)
    assert game.trackingFacade.getJackGoal() is None and not game.trackingFacade.getAllPoliceLocations()


def test_a_legal_setup_places_everything_as_entered():
    random.seed(0)
    game = Engine(mode=ENTERED)
    setup = setupFor(game, timeOfCrime=2)
    act(game, setup)
    tf = game.trackingFacade
    assert [loc.id for loc in tf.getAllPoliceLocations()] == [c.id for c in setup.police]
    assert tf.getJackLoc() == setup.murders[0] and tf.getJackGoal() == setup.hideout
    assert [s.id for s in tf.publicRecord.crimeScenesTonight] == [setup.murders[0].id]
    assert tf.getMove() == 5 - 2  # Time of the Crime II
    assert isinstance(game.fsm.currentState, EscapeTheNight)


@pytest.mark.parametrize(
    "breakIt, message",
    [
        (lambda s, g: setattr(s, "police", s.police[:4]), "five officers"),
        (lambda s, g: setattr(s, "police", (s.police[0],) * 5), "five officers"),
        (
            lambda s, g: setattr(
                s,
                "police",
                (
                    *s.police[:4],
                    next(c for c in g.graphFacade.getAllCrossings() if c not in g.graphFacade.getYellowCrossings()),
                ),
            ),
            "crossing the rules don't allow",
        ),
        (
            lambda s, g: setattr(
                s,
                "murders",
                (next(sp for sp in g.graphFacade.getAllSpots() if sp not in g.graphFacade.getRedSpots()),),
            ),
            "red spot",
        ),
        (lambda s, g: setattr(s, "murders", s.murders * 2), "1 murder spot"),
        (lambda s, g: setattr(s, "timeOfCrime", 6), "Time of the Crime"),
        (lambda s, g: setattr(s, "hideout", None), "hideout"),
    ],
)
def test_an_illegal_setup_is_refused(breakIt, message):
    game = Engine(mode=ENTERED)
    setup = setupFor(game)
    breakIt(setup, game)
    hell = game.fsm.currentState
    assert isinstance(hell, Hell)
    assert any(message in e for e in hell.setupErrors(setup))
    with pytest.raises(IllegalCommandError) as refused:
        act(game, setup)
    assert message in refused.value.why
    assert game.fsm.currentState is hell  # nothing happened


def test_later_nights_keep_the_officers_near_last_nights_crossings():  # G7
    random.seed(1)
    game = Engine(mode=ENTERED)
    act(game, setupFor(game))
    tf = game.trackingFacade
    goal = present(tf.getJackGoal())
    emit(game.ee, JackMoved(next(s for s in game.graphFacade.getAdjSpots(goal))))  # Jack walks to one step from home
    act(game, MoveJackNormal(goal))
    act(game, next(c for c in game.fsm.getAvailableCommands(activeActor(tf)) if type(c).__name__ == "DeclareEscape"))
    hell = game.fsm.currentState
    assert isinstance(hell, Hell)
    assert isinstance(hell, Hell) and tf.getNight() == 1 and not hell.needsHideout()
    prior = hell.priorPolice()
    free = [y for y in game.graphFacade.getYellowCrossings() if y not in prior]
    elsewhere = next(c for c in game.graphFacade.getAllCrossings() if c not in prior and c not in free)
    three = NightSetup(police=(*prior[:2], *free[:2], elsewhere), murders=tuple(hell.murderSpots()[:1]), timeOfCrime=3)
    assert len(free) == 2 and any("at most two" in e for e in hell.setupErrors(three))
    two = NightSetup(police=(*prior[:3], *free[:2]), murders=tuple(hell.murderSpots()[:1]), timeOfCrime=3)
    assert hell.setupErrors(two) == []


# ---------- a reported Jack ----------


def test_a_reported_jack_comes_with_an_entered_setup():
    # his hideout and murder spot aren't drawn: the mode has no reported Jack without one
    assert GameMode.reportedJack.setupEntered and GameMode.reportedJack.jackReported
    assert GameMode.enteredSetup.setupEntered and not GameMode.enteredSetup.jackReported
    assert not GameMode.simulated.setupEntered


def test_a_reported_jacks_setup_has_no_hideout():
    game = Engine(mode=REPORTED)
    hell = game.fsm.currentState
    assert isinstance(hell, Hell)
    assert not hell.needsHideout()
    setup = setupFor(game, hideout=False)
    setup.hideout = game.graphFacade.getPossibleHideouts()[0]
    assert any("hideout" in e for e in hell.setupErrors(setup))


def test_a_reported_jack_reports_his_move_kinds():
    game = Engine(mode=REPORTED)
    act(game, setupFor(game, hideout=False))
    cmds = game.fsm.getAvailableCommands(activeActor(game.trackingFacade))
    kinds = {(type(c).__name__, getattr(c, "kind", None)) for c in cmds}
    assert kinds == {
        ("ReportJackMove", MoveKind.normal),
        ("ReportJackMove", MoveKind.alley),
        ("ReportJackMove", MoveKind.coach),
        ("ReportJackEscape", None),
        ("ReportJackStuck", None),
    }


def test_a_reported_move_uses_a_move_and_hides_jack():
    game = Engine(mode=REPORTED)
    act(game, setupFor(game, hideout=False))
    tf = game.trackingFacade
    left = tf.movesLeft()
    act(game, ReportJackMove(MoveKind.normal))
    assert tf.getJackLoc() is None and tf.movesLeft() == left - 1
    assert isinstance(game.fsm.currentState, HuntingTheMonster)
    assert tf.lastMoveKind() == MoveKind.normal


def test_a_reported_coach_is_two_legs_and_one_token():
    game = Engine(mode=REPORTED)
    act(game, setupFor(game, hideout=False))
    tf = game.trackingFacade
    left, coaches = tf.movesLeft(), tf.tokens().coach
    act(game, ReportJackMove(MoveKind.coach))
    assert tf.movesLeft() == left - 2 and tf.tokens().coach == coaches - 1
    assert not tf.coachInProgress()


def test_the_belief_follows_a_reported_jack():
    game = Engine(seed=4, mode=REPORTED)
    setup = setupFor(game, hideout=False)
    act(game, setup)
    tf = game.trackingFacade
    murder = setup.murders[0]
    assert tf.getJackLocBelief()[murder] == pytest.approx(1.0, abs=0.05)
    act(game, ReportJackMove(MoveKind.normal))
    belief = tf.getJackLocBelief()
    assert belief.get(murder, 0) < 0.5 and any(
        p > 0 for s, p in belief.items() if s in game.graphFacade.getAdjSpots(murder)
    )


def test_searches_and_arrests_take_the_reported_result():
    game = Engine(mode=REPORTED)
    act(game, setupFor(game, hideout=False))
    tf = game.trackingFacade
    act(game, ReportJackMove(MoveKind.normal))
    for _ in steps():
        if game.phase() is not TurnPhase.policeMove:
            break
        officer = activeActor(tf)
        act(game, MovePolice(officer, present(tf.getPoliceLocation(officer))))
    state = game.fsm.currentState
    assert isinstance(state, CluesAndSuspicion)
    search = next(c for c in game.fsm.getAvailableCommands(activeActor(tf)) if isinstance(c, PoliceSearch))
    officer = activeActor(tf).actorType
    with pytest.raises(IllegalCommandError, match="needs its result"):
        act(game, search)  # no result: refused
    assert activeActor(tf).actorType == officer and not tf.publicRecord.cluesTonight
    search.clue = True
    act(game, search)
    assert [s.id for s in tf.publicRecord.cluesTonight] == [search.at.id]


def test_a_reported_arrest_ends_the_game():
    game = Engine(mode=REPORTED)
    act(game, setupFor(game, hideout=False))
    tf = game.trackingFacade
    act(game, ReportJackMove(MoveKind.normal))
    for _ in steps():
        if game.phase() is not TurnPhase.policeMove:
            break
        officer = activeActor(tf)
        act(game, MovePolice(officer, present(tf.getPoliceLocation(officer))))
    arrest = next(c for c in game.fsm.getAvailableCommands(activeActor(tf)) if isinstance(c, PoliceArrest))
    arrest.arrested = True
    act(game, arrest)
    assert game.end() is GameEnd.jackArrested


def test_a_reported_escape_ends_the_night_and_waits_for_the_next_setup():
    game = Engine(mode=REPORTED)
    act(game, setupFor(game, hideout=False))
    act(game, ReportJackEscape())
    assert isinstance(game.fsm.currentState, Hell) and game.trackingFacade.getNight() == 1


def test_a_whole_reported_game_reaches_jacks_win():
    game = Engine(mode=REPORTED)
    for night in range(4):
        act(game, setupFor(game, hideout=False))
        if night == 2:  # the double event: the police act first
            playPoliceTurn(game)
        act(game, ReportJackMove(MoveKind.normal))
        playPoliceTurn(game)
        act(game, ReportJackEscape())
    assert game.end() is GameEnd.jackEscaped


def test_a_stuck_reported_jack_loses():
    game = Engine(mode=REPORTED)
    act(game, setupFor(game, hideout=False))
    act(game, ReportJackStuck())
    assert game.end() is GameEnd.jackStuck


def test_the_police_observation_works_without_knowing_jack():
    game = Engine(mode=REPORTED)
    act(game, setupFor(game, hideout=False))
    act(game, ReportJackMove(MoveKind.normal))
    obs = Encoding(game.graphFacade).observe(Side.police, game)
    assert not obs["privileged"]["jack_location"].any() and not obs["privileged"]["jack_distance"].any()
    spots = obs["spots"]
    assert isinstance(spots, np.ndarray) and spots[:, 0].sum() == pytest.approx(1.0, abs=1e-3)  # the location belief
