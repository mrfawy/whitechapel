"""The four nights, each started by NightStart from the table of nights
(env/components/track/nights.py; rulebook pp. 10-12, 19-21)."""

import pytest

from packages.env.tests.jack_moves import headHome
from whitechapel.core.testing.bounded import steps
from whitechapel.env.components.track.nights import NIGHTS
from whitechapel.env.engine import Engine
from whitechapel.env.events.jack_events import JackSelectedHideout
from whitechapel.env.fsm.escape_the_night import EscapeTheNight
from whitechapel.env.fsm.game_end import GameEnd
from whitechapel.env.fsm.game_end_state import GameEndState
from whitechapel.env.fsm.game_mode import GameMode
from whitechapel.env.fsm.hell import Hell
from whitechapel.env.fsm.hunting_the_monster import HuntingTheMonster
from whitechapel.env.fsm.night_phase import NightPhase
from whitechapel.env.fsm.night_start import NightStart
from whitechapel.env.testing.actors import activeActor


def jackGoesHome(game: Engine):
    """Play on, Jack walking home and declaring, the police doing the first legal
    thing, until the night ends."""
    trackingFacade = game.trackingFacade
    night = trackingFacade.night()
    for _ in steps():
        if trackingFacade.night() != night or game.fsm.isEndState(game.fsm.currentState):
            return
        actor = activeActor(trackingFacade)
        commands = game.fsm.getAvailableCommands(actor)
        if isinstance(game.fsm.currentState, EscapeTheNight):
            command = headHome(game.graphFacade, commands, trackingFacade.hideout())
        else:
            command = commands[0]
        game.fsm.processCmd(command, actor)


@pytest.mark.parametrize("night", range(4))
def test_each_night_gets_its_tokens_from_the_table(events, graphFacade, trackingFacade, night):
    tonight = NightStart(events, trackingFacade, graphFacade, night, GameMode.simulated).night
    assert tonight.number == night and tonight.rules == NIGHTS[night]
    assert tonight.rules.doubleEvent == (night == 2)


def test_a_night_start_goes_straight_on_to_the_setup(events, graphFacade, trackingFacade, fsm):
    fsm.switchToState(NightStart(events, trackingFacade, graphFacade, 1, GameMode.enteredSetup))
    assert trackingFacade.night() == 1 and isinstance(fsm.currentState, Hell)


def test_only_the_first_night_chooses_the_hideout():
    hideouts = []
    game = Engine(seed=0)
    game.events.on(JackSelectedHideout.id, hideouts.append)
    first = game.trackingFacade.hideout()
    assert first is not None
    jackGoesHome(game)
    assert game.trackingFacade.night() == 1
    assert hideouts == [] and game.trackingFacade.hideout() == first


def test_the_nights_follow_one_another_and_jack_wins_after_the_last():
    game = Engine(seed=0)
    trackingFacade = game.trackingFacade
    seen = []
    for _ in range(4):
        if game.fsm.isEndState(game.fsm.currentState):
            break
        night = trackingFacade.night()
        seen.append(night)
        # each night starts with its tokens and, on night 3, with the police
        state = game.fsm.currentState
        assert isinstance(state, NightPhase)
        tonight = state.night
        assert (trackingFacade.tokens().coach, trackingFacade.tokens().alley) == (
            NIGHTS[night].coachMoves,
            NIGHTS[night].alleyMoves,
        )
        assert tonight.priorMurders == tuple(trackingFacade.murders()[: -tonight.rules.murders])
        expected = HuntingTheMonster if NIGHTS[night].doubleEvent else EscapeTheNight
        assert isinstance(game.fsm.currentState, expected)
        jackGoesHome(game)
    state = game.fsm.currentState  # this seeded game (packages/env/tests/fsm/conftest.py) goes the distance
    assert seen == [0, 1, 2, 3]
    assert isinstance(state, GameEndState) and state.end.jackWon
    assert state.end is GameEnd.jackEscaped


def test_the_double_event_has_two_crime_scenes():
    game = Engine(seed=0)
    for _ in range(2):
        jackGoesHome(game)
    trackingFacade = game.trackingFacade
    assert trackingFacade.night() == 2  # this seeded game reaches night 3
    first, second = trackingFacade.publicRecord.crimeScenesTonight
    assert first != second and trackingFacade.jackLocation() == second


def test_nothing_comes_after_the_end():
    game = Engine(seed=0)
    end = game.fsm.gameEnd(GameEnd.jackArrested)
    game.fsm.switchToState(end)
    with pytest.raises(RuntimeError, match="the game is over"):
        game.fsm.switchToState(NightStart(game.events, game.trackingFacade, game.graphFacade, 1, GameMode.simulated))
    assert game.fsm.currentState is end
