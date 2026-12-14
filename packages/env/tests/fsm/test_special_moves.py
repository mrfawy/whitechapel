"""Coach, alley and the night-3 double event (rulebook pp. 14, 19-21; doc/rl-review.md G4)."""

import random
from typing import TypeVar

import numpy as np

from packages.env.tests.blocked_spot import blockedSpot
from packages.env.tests.engine_parts import EngineParts
from whitechapel.env.commands.command import Command
from whitechapel.env.commands.jack_commands import MoveJackAlley, MoveJackCoach, MoveJackNormal
from whitechapel.env.components.graph.graph_facade import GraphFacade
from whitechapel.env.components.track.actor import Actor
from whitechapel.env.components.track.actor_type import ActorType
from whitechapel.env.components.track.night_rules import NightRules
from whitechapel.env.events.emit import emit
from whitechapel.env.events.game_events import NightAdvanced
from whitechapel.env.events.jack_events import JackKilled, JackPlaced, JackSelectedHideout
from whitechapel.env.events.level_events import AlleyMovesIdentified, CoachMovesIdentified, MoveTrackSet
from whitechapel.env.fsm.escape_the_night import EscapeTheNight
from whitechapel.env.fsm.game_mode import GameMode
from whitechapel.env.fsm.hell import Hell
from whitechapel.env.fsm.hunting_the_monster import HuntingTheMonster
from whitechapel.env.fsm.night import Night
from whitechapel.env.fsm.night_start import NightStart

JACK = Actor(actorType=ActorType.jack)
C = TypeVar("C", bound=Command)


def jackTurn(start="n71", hideout="n1", coach=1, alley=1, killAt=4, *, cutOff=False):
    """Jack's turn on a fresh engine: his murder at `start` (or, cut off, on a
    spot the five officers surround), these tokens, his pawn at `killAt`."""
    engine = EngineParts.new()
    events, graphFacade, trackingFacade, s = engine.events, engine.graphFacade, engine.trackingFacade, engine.fsm
    if cutOff:
        spot, around = blockedSpot(graphFacade)
        start = spot.id
        engine.placeOfficers(around)
    emit(events, JackSelectedHideout(at=graphFacade.spot(hideout)))
    emit(events, CoachMovesIdentified(coach))
    emit(events, AlleyMovesIdentified(alley))
    emit(events, MoveTrackSet(killAt))
    emit(events, JackPlaced(graphFacade.spot(start)))
    emit(events, JackKilled(graphFacade.spot(start)))
    s.switchToState(
        EscapeTheNight(events, trackingFacade, graphFacade, Night(0, NightRules(coachMoves=coach, alleyMoves=alley)))
    )
    return events, graphFacade, trackingFacade, s


def of(commands: list[Command], kind: type[C]) -> list[C]:
    return [c for c in commands if type(c) is kind]


def test_tokens_per_night_follow_the_rulebook(events, graphFacade, trackingFacade):
    expected = {0: (3, 2), 1: (2, 2), 2: (2, 1), 3: (1, 1)}
    for night, (coach, alley) in expected.items():
        rules = NightStart(events, trackingFacade, graphFacade, night, GameMode.simulated).night.rules
        assert (rules.coachMoves, rules.alleyMoves) == (coach, alley)
        assert rules.doubleEvent == (night == 2)


def test_coach_passes_police_takes_two_legs_and_one_token():
    events, graphFacade, trackingFacade, s = jackTurn(cutOff=True)
    start = trackingFacade.jackLocation()
    commands = s.getAvailableCommands(JACK)
    assert of(commands, MoveJackNormal) == []  # the officers around him block every street
    legs1 = of(commands, MoveJackCoach)
    assert legs1, "the coach ignores police"
    move0 = trackingFacade.pawnPosition()
    s.processCmd(legs1[0], JACK)
    assert isinstance(s.currentState, EscapeTheNight)  # still Jack's turn
    assert trackingFacade.tokens().coach == 0
    commands = s.getAvailableCommands(JACK)
    legs2 = of(commands, MoveJackCoach)
    assert legs2 and len(legs2) == len(commands)
    assert start not in [c.to for c in legs2] and legs1[0].to not in [c.to for c in legs2]
    s.processCmd(legs2[0], JACK)
    assert isinstance(s.currentState, HuntingTheMonster)  # police only after both legs
    assert trackingFacade.pawnPosition() == move0 + 2  # two spaces on the move track
    assert trackingFacade.isClue(legs1[0].to) and trackingFacade.jackLocation() == legs2[0].to


def test_no_coach_without_a_token_or_with_one_move_left():
    _, _, _, s = jackTurn(coach=0)
    assert of(s.getAvailableCommands(JACK), MoveJackCoach) == []
    _, _, trackingFacade, s = jackTurn(coach=1, killAt=18)  # one move left: square 15
    assert trackingFacade.movesLeft() == 1
    assert of(s.getAvailableCommands(JACK), MoveJackCoach) == []


def test_alley_goes_to_another_circle_on_the_block():
    graphFacade = GraphFacade()
    start = next(sp for sp in graphFacade.spots() if len(graphFacade.alleyDestinations(sp)) >= 3)
    events, graphFacade, trackingFacade, s = jackTurn(start=start.id)
    alleys = of(s.getAvailableCommands(JACK), MoveJackAlley)
    assert sorted(c.to.id for c in alleys) == sorted(d.id for d in graphFacade.alleyDestinations(start))
    s.processCmd(alleys[0], JACK)
    assert trackingFacade.tokens().alley == 0
    assert trackingFacade.jackLocation() == alleys[0].to
    assert isinstance(s.currentState, HuntingTheMonster)
    _, _, _, s = jackTurn(start=start.id, alley=0)
    assert of(s.getAvailableCommands(JACK), MoveJackAlley) == []


def test_a_special_move_onto_the_hideout_does_not_end_the_night():
    graphFacade = GraphFacade()
    start = graphFacade.spot("n71")
    hideout = graphFacade.neighbouringSpots(start)[0]
    events, graphFacade, trackingFacade, s = jackTurn(start="n71", hideout=hideout.id)
    leg1 = next(c for c in of(s.getAvailableCommands(JACK), MoveJackCoach) if c.to == hideout)
    s.processCmd(leg1, JACK)
    assert trackingFacade.night() == 0 and isinstance(s.currentState, EscapeTheNight)


def test_double_event_two_crime_scenes_police_first(events, graphFacade, trackingFacade, fsm):
    random.seed(4)
    s = fsm
    emit(events, NightAdvanced(2))
    emit(events, JackSelectedHideout(at=graphFacade.spot("n1")))
    lx = Night(2, NightRules(coachMoves=2, alleyMoves=1, murders=2), timeOfCrimeWeights=(1, 0, 0, 0, 0))
    s.switchToState(Hell(events, trackingFacade, graphFacade, lx, random.Random(4)))
    first, second = trackingFacade.publicRecord.crimeScenesTonight
    assert first != second and trackingFacade.jackLocation() == second
    assert trackingFacade.isClue(first) and trackingFacade.isClue(second)  # both are on Jack's sheet tonight
    assert trackingFacade.pawnPosition() == 5  # killed at I and I+1: his first move is used up
    assert isinstance(s.currentState, HuntingTheMonster)  # the detectives act first
    bt = trackingFacade.belief
    assert set(np.flatnonzero(bt.locationBelief())) == {first.idx, second.idx}
    assert (bt.visitedShare()[[first.idx, second.idx]] == 1).all()  # every route visited both
