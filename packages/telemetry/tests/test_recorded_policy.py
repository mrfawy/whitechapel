"""A traced game's recorded moves as a side's policy (telemetry/recorded_policy.py):
the game played again as it was, and a game that goes otherwise refused."""

import random
from dataclasses import replace

import pytest

from packages.telemetry.tests.toy_games import plainEnv, play, recorder
from whitechapel.core.observation_keys import EPISODE_END
from whitechapel.core.play_episode import playEpisode
from whitechapel.telemetry.recorded_policy import RecordedPolicy
from whitechapel.telemetry.trace import Trace
from whitechapel.toy.toy_side import ToySide


def traced() -> Trace:
    """A trace of toy games, some of their seeds drawn by the env."""
    recording = recorder()
    recording.trace.name = "eval-0"
    rng = random.Random(9)
    for seed in (4, None, 13, None):
        play(recording, rng, seed)
    return recording.trace


def seats(trace: Trace, game: int) -> dict[ToySide, RecordedPolicy]:
    row = trace.games[game]
    return {side: RecordedPolicy(side, trace, row) for side in (ToySide.runner, ToySide.chaser)}


def test_recorded_seats_play_each_game_again_move_for_move_to_its_winner():
    trace = traced()
    for row in trace.games:
        env = plainEnv()
        played = playEpisode(env, seats(trace, row.game), row.seed)
        assert [(side.value, action) for side, action in played.actions] == [
            (d.side, d.action) for d in trace.decisionsOf(row)
        ]
        assert env.infos[ToySide.runner][EPISODE_END].winner.value == row.winner


def test_a_new_episode_plays_the_moves_again_from_the_first():
    trace = traced()
    players = seats(trace, 1)
    first = playEpisode(plainEnv(), players, trace.games[1].seed)
    assert playEpisode(plainEnv(), players, trace.games[1].seed) == first


def test_a_recorded_move_that_isnt_legal_is_refused_with_its_game_and_step():
    trace = traced()
    first, *rest = trace.decisionsOf(trace.games[0])
    moved = replace(trace, decisions=[replace(first, action=99), *rest])  # no node 99 on the toy board
    refusal = "trace eval-0 doesn't replay on this code: game 0, step 0: runner's recorded move 99 isn't legal"
    with pytest.raises(ValueError, match=refusal):
        playEpisode(plainEnv(), seats(moved, 0), trace.games[0].seed)


def test_a_move_recorded_for_the_side_not_to_move_is_refused():
    trace = traced()
    env = plainEnv()
    env.reset(seed=trace.games[0].seed)
    chaser = seats(trace, 0)[ToySide.chaser]  # the runner moves first
    with pytest.raises(ValueError, match="game 0, step 1: runner is to move, not chaser"):
        chaser.act(env, random.Random(0))


def test_a_game_that_goes_on_after_the_recorded_moves_is_refused():
    trace = traced()
    row = trace.games[0]
    cut = replace(trace, decisions=trace.decisionsOf(row)[:-2])
    with pytest.raises(ValueError, match="game 0 goes on after the"):
        playEpisode(plainEnv(), seats(cut, 0), row.seed)


def test_its_suggestion_is_the_next_recorded_move_and_asking_plays_nothing():
    trace = traced()
    env = plainEnv()
    env.reset(seed=trace.games[0].seed)
    runner = seats(trace, 0)[ToySide.runner]
    first = trace.decisionsOf(trace.games[0])[0].action
    assert runner.topActions(env, 3, random.Random(0)) == [(first, None)]
    assert runner.act(env, random.Random(0)) == first
    assert runner.label == "random, as recorded in game 0 of eval-0"
