"""Whole games through the FSM, seeded so they are reproducible (doc/rl-review.md S8)."""

import random

from whitechapel.core.testing.bounded import steps
from whitechapel.env.commands.jack_commands import DeclareEscape, SkipDeclare
from whitechapel.env.commands.police_commands import MovePolice, PoliceSearch
from whitechapel.env.components.track.actor_type import ActorType
from whitechapel.env.fsm.game_end_state import GameEndState
from whitechapel.env.fsm.game_status import GameStatus
from whitechapel.env.fsm.game_status_reason import GameStatusReason
from whitechapel.env.fsm.hunting_the_monster import HuntingTheMonster
from whitechapel.env.game import Game
from whitechapel.env.testing.actors import activeActor


def play(game: Game, jackPolicy):
    """Police stay put (always legal, G1) and only search, so Jack is never arrested.

    Returns the number of moves Jack made in each night.
    """
    tf = game.trackingFacade
    movesPerNight = {}
    for _ in steps(2000):
        if game.getStatus() != GameStatus.IN_PROGRESS:
            break
        actor = activeActor(tf)
        cmds = game.fsm.getAvailableCommands(actor)
        if actor.actorType == ActorType.jack:
            cmd = jackPolicy(game, cmds)
            if hasattr(cmd, "to"):  # a move (not a declare decision)
                movesPerNight[tf.getNight()] = movesPerNight.get(tf.getNight(), 0) + 1
        elif isinstance(game.fsm.currentState, HuntingTheMonster):
            here = tf.getPoliceLocation(actor)
            cmd = next(c for c in cmds if isinstance(c, MovePolice) and c.to == here)
        else:
            cmd = next(c for c in cmds if isinstance(c, PoliceSearch))
        game.fsm.processCmd(cmd, actor)
    return movesPerNight


def avoidHideout(game, cmds):
    if any(isinstance(c, SkipDeclare) for c in cmds):
        return next(c for c in cmds if isinstance(c, SkipDeclare))
    goal = game.trackingFacade.getJackGoal()
    return random.choice([c for c in cmds if c.to != goal] or cmds)


def headHome(game, cmds):
    if any(isinstance(c, DeclareEscape) for c in cmds):
        return next(c for c in cmds if isinstance(c, DeclareEscape))
    goal = game.trackingFacade.getJackGoal()
    return min(cmds, key=lambda c: game.graphFacade.spotDistance(c.to, goal))


def test_jack_runs_out_of_moves():
    random.seed(7)  # the test's own choices
    game = Game(seed=7)
    tf = game.trackingFacade
    movesAllowed = tf.movesLeft()  # 15 when killing at I
    moves = play(game, avoidHideout)
    assert game.getStatus() == GameStatus.JACK_LOST
    end = game.fsm.currentState
    assert isinstance(end, GameEndState) and end.reason == GameStatusReason.JackHasNoValidMoves
    assert moves == {0: movesAllowed}  # exactly the moves the track allows (G5)
    assert 15 <= movesAllowed <= 19


def test_jack_gets_home_every_night():
    # Greedy Jack ignores police when measuring distance, so police standing still
    # can block him; this seed gives a board where he gets home every night.
    random.seed(3)  # the test's own choices
    game = Game(seed=3)
    hideouts = set()

    def headHomeNotingTheHideout(game, cmds):
        hideouts.add(game.trackingFacade.getJackGoal())
        return headHome(game, cmds)

    moves = play(game, headHomeNotingTheHideout)
    assert game.getStatus() == GameStatus.JACK_WON
    assert len(hideouts) == 1  # one hideout for the whole game (rulebook p. 12)
    assert sorted(moves) == [0, 1, 2, 3]
    assert all(1 <= m <= 19 for m in moves.values())


def setupOf(game: Game) -> tuple:
    """What a game's first night drew: the hideout, Jack's spot, the officers."""
    tf = game.trackingFacade
    return tf.getJackGoal(), tf.getJackLoc(), tuple(tf.getAllPoliceLocations())


def test_a_game_draws_from_its_own_generator_never_from_pythons():
    # games side by side (the game server's rooms, each on its own thread) can't change
    # each other's draws: a game's seed alone decides them, and Python's random is untouched
    random.seed(1)
    first = setupOf(Game(seed=5))
    random.seed(2)
    before = random.getstate()
    assert setupOf(Game(seed=5)) == first
    assert random.getstate() == before
    assert setupOf(Game(seed=6)) != first
