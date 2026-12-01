"""Hunting the Monster (rulebook p. 16): the officers move one after another."""

import random

from commands.police_commands import MovePolice
from components.track.actor import Actor
from components.track.actor_type import OFFICERS
from events.police_events import PoliceMoved
from fsm.clues_and_suspicion import CluesAndSuspicion
from fsm.hunting_the_monster import HuntingTheMonster
from fsm.level_config import LevelConfig
from tests.present import activeActor

NIGHT = LevelConfig(availableCoachMoves=1, availableAlleyMoves=1)


def hunting(engine) -> HuntingTheMonster:
    return HuntingTheMonster(engine.ee, engine.tf, engine.gf, NIGHT)


def test_the_officers_move_in_turn_then_clues_and_suspicion(engine, tf, fsm):
    engine.placeOfficers(random.sample(engine.gf.getAllCrossings(), 5))
    fsm.switchToState(hunting(engine))
    for officer in OFFICERS:
        assert tf.getActiveActor() == Actor(actorType=officer)
        cmd = random.choice(fsm.getAvailableCommands(Actor(actorType=officer)))
        assert isinstance(cmd, MovePolice) and cmd.police.actorType == officer
        fsm.processCmd(cmd, Actor(actorType=officer))
    assert isinstance(fsm.currentState, CluesAndSuspicion)


def test_officers_may_stay_put(engine, tf, fsm):  # G1: rulebook p. 16, move 0, 1 or 2 crossings
    engine.placeOfficers(random.sample(engine.gf.getAllCrossings(), 5))
    fsm.switchToState(hunting(engine))
    for officer in OFFICERS:
        actor = Actor(actorType=officer)
        here = tf.getPoliceLocation(actor)
        stay = MovePolice(actor, here)
        assert stay in fsm.getAvailableCommands(actor), f"{officer} can't stay on {here}"
        fsm.processCmd(stay, actor)
    assert isinstance(fsm.currentState, CluesAndSuspicion)


def test_no_listener_buildup_across_rounds(engine, ee, tf, fsm):  # S9
    engine.placeOfficers(random.sample(engine.gf.getAllCrossings(), 5))
    counts = []
    for _ in range(3):
        fsm.switchToState(hunting(engine))
        for _ in OFFICERS:
            actor = activeActor(tf)
            fsm.processCmd(random.choice(fsm.getAvailableCommands(actor)), actor)
        counts.append(len(ee.listeners(PoliceMoved.id)))
    assert counts[0] == counts[1] == counts[2]
