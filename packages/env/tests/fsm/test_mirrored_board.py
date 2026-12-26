"""Driving the engine from a physical board (GameMode):
an entered setup, and a reported Jack whose position the engine never knows."""

import random

import numpy as np
import pytest

from thoth.core.testing.bounded import steps
from thoth.core.testing.present import present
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
from whitechapel.env.rl.representations.police_critic import hiddenTruth
from whitechapel.env.rl.representations.police_representation import PoliceRepresentation
from whitechapel.env.rl.views.police_view import PoliceView
from whitechapel.env.testing.actors import actingActor, activeActor

ENTERED = GameMode.enteredSetup
REPORTED = GameMode.reportedJack


def act(game: Engine, command):
    game.fsm.processCmd(command, actingActor(game.trackingFacade))


def setupFor(game: Engine, *, timeOfCrime: int = 3, hideout: bool = True) -> NightSetup:
    """A legal setup for the night the game waits on."""
    hell = game.fsm.currentState
    assert isinstance(hell, Hell)
    murders = hell.murderSpots()[: hell.murderCount()]
    prior = hell.priorPolice()
    police = prior if prior else hell.policeCrossings()[:5]
    home = game.graphFacade.possibleHideouts()[0] if hideout and hell.needsHideout() else None
    return NightSetup(police=tuple(police), murders=tuple(murders), timeOfCrime=timeOfCrime, hideout=home)


def playPoliceTurn(game: Engine, *, clue: bool = False):
    """Every officer stays put and searches (with a reported Jack: the given result)."""
    trackingFacade = game.trackingFacade
    for _ in steps():
        if game.phase() is not TurnPhase.policeMove:
            break
        here = present(trackingFacade.policeLocation(activeActor(trackingFacade)))
        act(game, MovePolice(activeActor(trackingFacade), here))
    for _ in steps():
        if game.phase() not in (TurnPhase.policeClues, TurnPhase.policeSearching):
            break
        command = next(
            c for c in game.fsm.getAvailableCommands(activeActor(trackingFacade)) if isinstance(c, PoliceSearch)
        )
        if game.mode.jackReported:
            command.clue = clue
        act(game, command)


# ---------- an entered setup ----------


def test_an_entered_setup_waits_for_the_nights_setup():
    game = Engine(mode=ENTERED)
    assert isinstance(game.fsm.currentState, Hell)
    assert game.trackingFacade.hideout() is None and not game.trackingFacade.policeLocations()


def test_a_legal_setup_places_everything_as_entered():
    random.seed(0)
    game = Engine(mode=ENTERED)
    setup = setupFor(game, timeOfCrime=2)
    act(game, setup)
    trackingFacade = game.trackingFacade
    assert [loc.id for loc in trackingFacade.policeLocations()] == [c.id for c in setup.police]
    assert trackingFacade.jackLocation() == setup.murders[0] and trackingFacade.hideout() == setup.hideout
    assert [s.id for s in trackingFacade.publicRecord.crimeScenesTonight] == [setup.murders[0].id]
    assert trackingFacade.pawnPosition() == 5 - 2  # Time of the Crime II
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
                    next(c for c in g.graphFacade.crossings() if c not in g.graphFacade.yellowCrossings()),
                ),
            ),
            "crossing the rules don't allow",
        ),
        (
            lambda s, g: setattr(
                s,
                "murders",
                (next(sp for sp in g.graphFacade.spots() if sp not in g.graphFacade.redSpots()),),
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


def test_later_nights_keep_the_officers_near_last_nights_crossings():  # rulebook pp. 10-11
    random.seed(1)
    game = Engine(mode=ENTERED)
    act(game, setupFor(game))
    trackingFacade = game.trackingFacade
    goal = present(trackingFacade.hideout())
    emit(
        game.events, JackMoved(next(s for s in game.graphFacade.neighbouringSpots(goal)))
    )  # Jack walks to one step from home
    act(game, MoveJackNormal(goal))
    act(
        game,
        next(
            c for c in game.fsm.getAvailableCommands(activeActor(trackingFacade)) if type(c).__name__ == "DeclareEscape"
        ),
    )
    hell = game.fsm.currentState
    assert isinstance(hell, Hell)
    assert isinstance(hell, Hell) and trackingFacade.night() == 1 and not hell.needsHideout()
    prior = hell.priorPolice()
    free = [y for y in game.graphFacade.yellowCrossings() if y not in prior]
    elsewhere = next(c for c in game.graphFacade.crossings() if c not in prior and c not in free)
    three = NightSetup(police=(*prior[:2], *free[:2], elsewhere), murders=tuple(hell.murderSpots()[:1]), timeOfCrime=3)
    assert len(free) == 2 and any("at most two" in e for e in hell.setupErrors(three))
    two = NightSetup(police=(*prior[:3], *free[:2]), murders=tuple(hell.murderSpots()[:1]), timeOfCrime=3)
    assert hell.setupErrors(two) == []
    # clicked in one by one: once two officers stand off last night's crossings, the rest take those (p. 11)
    assert set(hell.officerCrossings(free[:2])) == set(prior)
    assert set(free) <= set(hell.officerCrossings(prior[:1])) and prior[0] not in hell.officerCrossings(prior[:1])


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
    setup.hideout = game.graphFacade.possibleHideouts()[0]
    assert any("hideout" in e for e in hell.setupErrors(setup))


def test_a_reported_jack_reports_his_move_kinds():
    game = Engine(mode=REPORTED)
    act(game, setupFor(game, hideout=False))
    commands = game.fsm.getAvailableCommands(activeActor(game.trackingFacade))
    kinds = {(type(c).__name__, getattr(c, "kind", None)) for c in commands}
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
    trackingFacade = game.trackingFacade
    left = trackingFacade.movesLeft()
    act(game, ReportJackMove(MoveKind.normal))
    assert trackingFacade.jackLocation() is None and trackingFacade.movesLeft() == left - 1
    assert isinstance(game.fsm.currentState, HuntingTheMonster)
    assert trackingFacade.lastMoveKind() == MoveKind.normal


def test_a_reported_coach_is_two_legs_and_one_token():
    game = Engine(mode=REPORTED)
    act(game, setupFor(game, hideout=False))
    trackingFacade = game.trackingFacade
    left, coaches = trackingFacade.movesLeft(), trackingFacade.tokens().coach
    act(game, ReportJackMove(MoveKind.coach))
    assert trackingFacade.movesLeft() == left - 2 and trackingFacade.tokens().coach == coaches - 1
    assert not trackingFacade.coachInProgress()


def test_the_belief_follows_a_reported_jack():
    game = Engine(seed=4, mode=REPORTED)
    setup = setupFor(game, hideout=False)
    act(game, setup)
    trackingFacade = game.trackingFacade
    murder = setup.murders[0]
    assert trackingFacade.jackLocationBelief()[murder] == pytest.approx(1.0, abs=0.05)
    act(game, ReportJackMove(MoveKind.normal))
    belief = trackingFacade.jackLocationBelief()
    assert belief.get(murder, 0) < 0.5 and any(
        p > 0 for s, p in belief.items() if s in game.graphFacade.neighbouringSpots(murder)
    )


def test_searches_and_arrests_take_the_reported_result():
    game = Engine(mode=REPORTED)
    act(game, setupFor(game, hideout=False))
    trackingFacade = game.trackingFacade
    act(game, ReportJackMove(MoveKind.normal))
    for _ in steps():
        if game.phase() is not TurnPhase.policeMove:
            break
        officer = activeActor(trackingFacade)
        act(game, MovePolice(officer, present(trackingFacade.policeLocation(officer))))
    state = game.fsm.currentState
    assert isinstance(state, CluesAndSuspicion)
    search = next(c for c in game.fsm.getAvailableCommands(activeActor(trackingFacade)) if isinstance(c, PoliceSearch))
    officer = activeActor(trackingFacade).actorType
    with pytest.raises(IllegalCommandError, match="needs its result"):
        act(game, search)  # no result: refused
    assert activeActor(trackingFacade).actorType == officer and not trackingFacade.publicRecord.cluesTonight
    search.clue = True
    act(game, search)
    assert [s.id for s in trackingFacade.publicRecord.cluesTonight] == [search.at.id]


def test_a_reported_arrest_ends_the_game():
    game = Engine(mode=REPORTED)
    act(game, setupFor(game, hideout=False))
    trackingFacade = game.trackingFacade
    act(game, ReportJackMove(MoveKind.normal))
    for _ in steps():
        if game.phase() is not TurnPhase.policeMove:
            break
        officer = activeActor(trackingFacade)
        act(game, MovePolice(officer, present(trackingFacade.policeLocation(officer))))
    arrest = next(c for c in game.fsm.getAvailableCommands(activeActor(trackingFacade)) if isinstance(c, PoliceArrest))
    arrest.arrested = True
    act(game, arrest)
    assert game.end() is GameEnd.jackArrested


def test_a_reported_escape_ends_the_night_and_waits_for_the_next_setup():
    game = Engine(mode=REPORTED)
    act(game, setupFor(game, hideout=False))
    act(game, ReportJackEscape())
    assert isinstance(game.fsm.currentState, Hell) and game.trackingFacade.night() == 1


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
    obs = PoliceRepresentation().observation(PoliceView(game))
    truth = hiddenTruth(game)  # which the critic reads: unknown
    assert not truth["jack_location"].any() and not truth["jack_distance"].any()
    spots = obs["spots"]
    assert isinstance(spots, np.ndarray) and spots[:, 0].sum() == pytest.approx(1.0, abs=1e-3)  # the location belief
