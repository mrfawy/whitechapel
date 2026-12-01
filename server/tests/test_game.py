"""Whole games through the FSM, seeded so they are reproducible (doc/rl-review.md S8)."""

import random

from commands.jack_commands import DeclareEscape, SkipDeclare
from commands.police_commands import MovePolice, PoliceSearch
from components.track.actor_type import ActorType
from components.track.move_track import LAST_SQUARE
from fsm.game_status import GameStatus
from fsm.game_status_reason import GameStatusReason
from fsm.hunting_the_monster import HuntingTheMonster
from game import Game
from tests.bounded import steps


def play(game: Game, jackPolicy):
    """Police stay put (always legal, G1) and only search, so Jack is never arrested.

    Returns the number of moves Jack made in each night.
    """
    tf = game.trackingFacade
    movesPerNight = {}
    for _ in steps(2000):
        if game.getStatus() != GameStatus.IN_PROGRESS:
            break
        actor = tf.getActiveActor()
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
    return min(cmds, key=lambda c: game.graphFacade.dist(c.to, goal))


def test_jack_runs_out_of_moves():
    random.seed(7)
    game = Game()
    tf = game.trackingFacade
    movesAllowed = LAST_SQUARE - tf.moveTracker.startMove  # 15 when killing at I
    moves = play(game, avoidHideout)
    assert game.getStatus() == GameStatus.JACK_LOST
    assert game.fsm.currentState.reason == GameStatusReason.JackHasNoValidMoves
    assert moves == {0: movesAllowed}  # exactly the moves the track allows (G5)
    assert 15 <= movesAllowed <= 19


def test_jack_gets_home_every_night():
    # Greedy Jack ignores police when measuring distance, so police standing still
    # can block him; this seed gives a board where he gets home every night.
    random.seed(3)
    game = Game()
    hideouts = set()

    def headHomeNotingTheHideout(game, cmds):
        hideouts.add(game.trackingFacade.getJackGoal())
        return headHome(game, cmds)

    moves = play(game, headHomeNotingTheHideout)
    assert game.getStatus() == GameStatus.JACK_WON
    assert len(hideouts) == 1  # one hideout for the whole game (rulebook p. 12)
    assert sorted(moves) == [0, 1, 2, 3]
    assert all(1 <= m <= 19 for m in moves.values())


def test_the_state_export_works_without_the_belief_and_before_the_first_setup():
    from fsm.game_options import GameOptions

    state = Game(belief=False).getGameSate()
    assert state["navGraph"] is None and state["candidate"] == []
    waiting = Game(options=GameOptions(setupEntered=True)).getGameSate()  # nothing placed yet
    assert waiting["highlightedSpots"] == [] and waiting["night"]["current"]["police"] == []
