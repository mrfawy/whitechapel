"""Hunting the Monster (rulebook p. 16): the officers move one after another."""

import random

from whitechapel.env.commands.police_commands import MovePolice
from whitechapel.env.components.track.actor import Actor
from whitechapel.env.components.track.actor_type import OFFICERS
from whitechapel.env.components.track.night_rules import NightRules
from whitechapel.env.events.police_events import PoliceMoved
from whitechapel.env.fsm.clues_and_suspicion import CluesAndSuspicion
from whitechapel.env.fsm.hunting_the_monster import HuntingTheMonster
from whitechapel.env.fsm.night import Night
from whitechapel.env.testing.actors import activeActor

NIGHT = Night(0, NightRules(coachMoves=1, alleyMoves=1))


def hunting(engine) -> HuntingTheMonster:
    return HuntingTheMonster(engine.events, engine.trackingFacade, engine.graphFacade, NIGHT)


def test_the_officers_move_in_turn_then_clues_and_suspicion(engine, trackingFacade, fsm):
    engine.placeOfficers(random.sample(engine.graphFacade.crossings(), 5))
    fsm.switchToState(hunting(engine))
    for officer in OFFICERS:
        assert trackingFacade.activeActor() == Actor(actorType=officer)
        command = random.choice(fsm.getAvailableCommands(Actor(actorType=officer)))
        assert isinstance(command, MovePolice) and command.police.actorType == officer
        fsm.processCmd(command, Actor(actorType=officer))
    assert isinstance(fsm.currentState, CluesAndSuspicion)


def test_officers_may_stay_put(engine, trackingFacade, fsm):  # G1: rulebook p. 16, move 0, 1 or 2 crossings
    engine.placeOfficers(random.sample(engine.graphFacade.crossings(), 5))
    fsm.switchToState(hunting(engine))
    for officer in OFFICERS:
        actor = Actor(actorType=officer)
        here = trackingFacade.policeLocation(actor)
        stay = MovePolice(actor, here)
        assert stay in fsm.getAvailableCommands(actor), f"{officer} can't stay on {here}"
        fsm.processCmd(stay, actor)
    assert isinstance(fsm.currentState, CluesAndSuspicion)


def test_no_listener_buildup_across_rounds(engine, events, trackingFacade, fsm):  # S9
    engine.placeOfficers(random.sample(engine.graphFacade.crossings(), 5))
    counts = []
    for _ in range(3):
        fsm.switchToState(hunting(engine))
        for _ in OFFICERS:
            actor = activeActor(trackingFacade)
            fsm.processCmd(random.choice(fsm.getAvailableCommands(actor)), actor)
        counts.append(len(events.listeners(PoliceMoved.id)))
    assert counts[0] == counts[1] == counts[2]
