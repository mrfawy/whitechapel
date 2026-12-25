"""Whole games through the engine (env/engine.py) and its FSM, seeded so they are reproducible."""

import random

from packages.env.tests.jack_moves import headHome
from thoth.core.testing.bounded import steps
from whitechapel.env.commands.command import Command
from whitechapel.env.commands.jack_commands import JackMove, SkipDeclare
from whitechapel.env.commands.police_commands import MovePolice, PoliceSearch
from whitechapel.env.engine import Engine
from whitechapel.env.fsm.game_end import GameEnd
from whitechapel.env.fsm.game_end_state import GameEndState
from whitechapel.env.fsm.turn_phase import TurnPhase
from whitechapel.env.testing.actors import activeActor


def play(game: Engine, jackPolicy):
    """Police stay put (always legal, rulebook p. 16) and only search, so Jack is never arrested.

    Returns the number of moves Jack made in each night.
    """
    trackingFacade = game.trackingFacade
    movesPerNight = {}
    for _ in steps(2000):
        if game.end() is not None:
            break
        actor = activeActor(trackingFacade)
        commands = game.fsm.getAvailableCommands(actor)
        police = POLICE.get(game.phase())
        command = police(game, commands) if police is not None else jackPolicy(game, commands)
        if isinstance(command, JackMove):
            movesPerNight[trackingFacade.night()] = movesPerNight.get(trackingFacade.night(), 0) + 1
        game.fsm.processCmd(command, actor)
    return movesPerNight


def stayPut(game: Engine, commands: list[Command]) -> Command:
    here = game.trackingFacade.policeLocation(activeActor(game.trackingFacade))
    return next(c for c in commands if isinstance(c, MovePolice) and c.to == here)


def search(game: Engine, commands: list[Command]) -> Command:
    return next(c for c in commands if isinstance(c, PoliceSearch))


# the police's part of each turn: they stay put and only search
POLICE = {TurnPhase.policeMove: stayPut, TurnPhase.policeClues: search, TurnPhase.policeSearching: search}


def avoidHideout(game, commands):
    if any(isinstance(c, SkipDeclare) for c in commands):
        return next(c for c in commands if isinstance(c, SkipDeclare))
    goal = game.trackingFacade.hideout()
    return random.choice([c for c in commands if c.to != goal] or commands)


def headHomeIn(game, commands):
    return headHome(game.graphFacade, commands, game.trackingFacade.hideout())


def test_jack_runs_out_of_moves():
    random.seed(7)  # the test's own choices
    game = Engine(seed=7)
    trackingFacade = game.trackingFacade
    movesAllowed = trackingFacade.movesLeft()  # 15 when killing at I
    moves = play(game, avoidHideout)
    assert game.end() is GameEnd.jackStuck and isinstance(game.fsm.currentState, GameEndState)
    assert moves == {0: movesAllowed}  # exactly the moves the track allows (rulebook pp. 6, 13-14, 18)
    assert 15 <= movesAllowed <= 19


def test_jack_gets_home_every_night():
    # Greedy Jack ignores police when measuring distance, so police standing still
    # can block him; this seed gives a board where he gets home every night.
    random.seed(3)  # the test's own choices
    game = Engine(seed=3)
    hideouts = set()

    def headHomeNotingTheHideout(game, commands):
        hideouts.add(game.trackingFacade.hideout())
        return headHomeIn(game, commands)

    moves = play(game, headHomeNotingTheHideout)
    assert game.end() is GameEnd.jackEscaped
    assert len(hideouts) == 1  # one hideout for the whole game (rulebook p. 12)
    assert sorted(moves) == [0, 1, 2, 3]
    assert all(1 <= m <= 19 for m in moves.values())


def setupOf(game: Engine) -> tuple:
    """What a game's first night drew: the hideout, Jack's spot, the officers."""
    trackingFacade = game.trackingFacade
    return trackingFacade.hideout(), trackingFacade.jackLocation(), tuple(trackingFacade.policeLocations())


def test_a_game_draws_from_its_own_generator_never_from_pythons():
    # games side by side (the game server's rooms, each on its own thread) can't change
    # each other's draws: a game's seed alone decides them, and Python's random is untouched
    random.seed(1)
    first = setupOf(Engine(seed=5))
    random.seed(2)
    before = random.getstate()
    assert setupOf(Engine(seed=5)) == first
    assert random.getstate() == before
    assert setupOf(Engine(seed=6)) != first
