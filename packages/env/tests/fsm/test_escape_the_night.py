"""Escape in the Night (rulebook pp. 15, 18-20): Jack's turn."""

import random

from packages.env.tests.blocked_spot import blockedSpot
from whitechapel.env.commands.jack_commands import DeclareEscape, MoveJackNormal
from whitechapel.env.components.track.actor import Actor
from whitechapel.env.components.track.actor_type import ActorType
from whitechapel.env.components.track.night_rules import NightRules
from whitechapel.env.events.emit import emit
from whitechapel.env.events.game_events import ActorActivated
from whitechapel.env.events.jack_events import JackPlaced, JackSelectedHideout
from whitechapel.env.fsm.escape_the_night import EscapeTheNight
from whitechapel.env.fsm.game_end import GameEnd
from whitechapel.env.fsm.game_end_state import GameEndState
from whitechapel.env.fsm.hunting_the_monster import HuntingTheMonster
from whitechapel.env.fsm.night import Night

NIGHT = Night(0, NightRules(coachMoves=1, alleyMoves=1))
JACK = Actor(actorType=ActorType.jack)


def escape(engine) -> EscapeTheNight:
    return EscapeTheNight(engine.events, engine.trackingFacade, engine.graphFacade, NIGHT)


def test_a_normal_move_ends_jacks_turn(engine, events, graphFacade, trackingFacade, fsm):
    emit(events, JackPlaced(random.choice(graphFacade.spots())))
    emit(events, JackSelectedHideout(at=graphFacade.spot("n83")))
    fsm.switchToState(escape(engine))
    assert trackingFacade.activeActor() == JACK
    command = random.choice(fsm.getAvailableCommands(JACK))
    assert isinstance(command, MoveJackNormal)
    fsm.processCmd(command, JACK)
    assert isinstance(fsm.currentState, HuntingTheMonster)


def test_declaring_escape_starts_the_next_night_until_the_last(engine, events, graphFacade, trackingFacade, fsm):
    goal = graphFacade.spot("n83")
    emit(events, JackSelectedHideout(at=goal))
    for night in range(4):
        emit(events, JackPlaced(graphFacade.spot("n71")))  # next to his hideout
        fsm.switchToState(escape(engine))
        assert trackingFacade.night() == night
        fsm.processCmd(MoveJackNormal(to=goal), JACK)
        assert trackingFacade.night() == night  # the night only ends when Jack declares (rulebook pp. 16, 18)
        fsm.processCmd(DeclareEscape(), JACK)
        if night < 3:
            assert trackingFacade.night() == night + 1
            # night 3 (index 2) starts with the police: the double event (rulebook pp. 14, 19-21)
            expected = HuntingTheMonster if night + 1 == 2 else EscapeTheNight
            assert isinstance(fsm.currentState, expected)
        else:
            assert isinstance(fsm.currentState, GameEndState) and fsm.currentState.end.jackWon


def jackCutOff(engine) -> None:
    """Jack on a spot the five officers cut off, with no coach or alley left: no legal move."""
    spot, around = blockedSpot(engine.graphFacade)
    emit(engine.events, JackSelectedHideout(at=engine.graphFacade.spot("n83")))
    emit(engine.events, JackPlaced(spot))
    engine.placeOfficers(around)


def test_legal_move_query_never_changes_the_game(engine, fsm):
    jackCutOff(engine)
    state = escape(engine)
    fsm.currentState = state  # inspect the state without entering it
    emit(engine.events, ActorActivated(ActorType.jack))
    assert state.getAvailableCommands(JACK) == []  # cut off, no tokens: no legal move
    assert fsm.currentState is state  # asking did not end the game


def test_no_legal_move_at_turn_start_ends_the_game(engine, fsm):
    jackCutOff(engine)
    fsm.switchToState(escape(engine))
    assert isinstance(fsm.currentState, GameEndState)
    assert fsm.currentState.end is GameEnd.jackStuck
