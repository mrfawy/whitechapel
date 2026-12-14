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
    return EscapeTheNight(engine.ee, engine.tf, engine.gf, NIGHT)


def test_a_normal_move_ends_jacks_turn(engine, ee, gf, tf, fsm):
    emit(ee, JackPlaced(random.choice(gf.getAllSpots())))
    emit(ee, JackSelectedHideout(at=gf.spot("n83")))
    fsm.switchToState(escape(engine))
    assert tf.getActiveActor() == JACK
    cmd = random.choice(fsm.getAvailableCommands(JACK))
    assert isinstance(cmd, MoveJackNormal)
    fsm.processCmd(cmd, JACK)
    assert isinstance(fsm.currentState, HuntingTheMonster)


def test_declaring_escape_starts_the_next_night_until_the_last(engine, ee, gf, tf, fsm):
    goal = gf.spot("n83")
    emit(ee, JackSelectedHideout(at=goal))
    for night in range(4):
        emit(ee, JackPlaced(gf.spot("n71")))  # next to his hideout
        fsm.switchToState(escape(engine))
        assert tf.getNight() == night
        fsm.processCmd(MoveJackNormal(to=goal), JACK)
        assert tf.getNight() == night  # the night only ends when Jack declares (G6)
        fsm.processCmd(DeclareEscape(), JACK)
        if night < 3:
            assert tf.getNight() == night + 1
            # night 3 (index 2) starts with the police: the double event (G4)
            expected = HuntingTheMonster if night + 1 == 2 else EscapeTheNight
            assert isinstance(fsm.currentState, expected)
        else:
            assert isinstance(fsm.currentState, GameEndState) and fsm.currentState.end.jackWon


def jackCutOff(engine) -> None:
    """Jack on a spot the five officers cut off, with no coach or alley left: no legal move."""
    spot, around = blockedSpot(engine.gf)
    emit(engine.ee, JackSelectedHideout(at=engine.gf.spot("n83")))
    emit(engine.ee, JackPlaced(spot))
    engine.placeOfficers(around)


def test_legal_move_query_never_changes_the_game(engine, fsm):  # S1
    jackCutOff(engine)
    state = escape(engine)
    fsm.currentState = state  # inspect the state without entering it
    emit(engine.ee, ActorActivated(ActorType.jack))
    assert state.getAvailableCommands(JACK) == []  # cut off, no tokens: no legal move
    assert fsm.currentState is state  # asking did not end the game


def test_no_legal_move_at_turn_start_ends_the_game(engine, fsm):  # S1
    jackCutOff(engine)
    fsm.switchToState(escape(engine))
    assert isinstance(fsm.currentState, GameEndState)
    assert fsm.currentState.end is GameEnd.jackStuck
