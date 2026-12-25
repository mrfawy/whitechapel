"""A traced game played again (telemetry/replay.py): every position as it was,
and a trace that doesn't play the same refused."""

import random
from dataclasses import replace

import pytest

from packages.telemetry.tests.drawn_games import drawnAndWon
from packages.telemetry.tests.toy_games import SHAPED, Played, play, position, recorder, rewards
from thoth.telemetry.game_row import DRAW
from thoth.telemetry.replay import replay
from thoth.telemetry.trace import Trace
from toychase.toy import GAME, TICTACTOE


def traced() -> tuple[Trace, list[Played]]:
    """A trace of toy games, some of their seeds drawn by the env, and what each showed as it was played."""
    recording = recorder()
    rng = random.Random(3)
    games = [play(recording, rng, seed) for seed in (21, None, None, 8, None)]
    return recording.trace, games


def test_a_replay_rebuilds_every_position_and_reward_of_every_game():
    trace, games = traced()
    for row, played in zip(trace.games, games, strict=True):
        replayed = Played()
        for env in replay(GAME, trace, row, rewards=SHAPED):
            replayed.positions.append(position(env))
        assert replayed.positions == played.positions
        assert rewards(env) == played.lastRewards  # the last step's, once the game is over


def test_a_trace_of_another_version_of_the_game_is_refused():
    trace, _ = traced()
    older = replace(trace, gameVersion=GAME.version - 1)
    with pytest.raises(ValueError, match="version"):
        next(replay(GAME, older, older.games[0]))


def test_a_trace_of_another_game_is_refused():
    trace, _ = traced()
    other = replace(trace, game="chess")
    with pytest.raises(ValueError, match="is of chess, not toy"):
        next(replay(GAME, other, other.games[0]))


def test_a_game_that_ends_otherwise_is_refused():
    trace, _ = traced()
    row = trace.games[0]
    other = "runner" if row.winner == "chaser" else "chaser"
    with pytest.raises(ValueError, match=f"{row.winner} won, not {other}"):
        list(replay(GAME, trace, replace(row, winner=other), rewards=SHAPED))


def test_a_move_of_the_wrong_side_is_refused():
    trace, _ = traced()
    row = trace.games[0]
    first, *rest = trace.decisionsOf(row)
    moved = replace(trace, decisions=[replace(first, side="chaser"), *rest])
    with pytest.raises(ValueError, match="step 0 was chaser's"):
        list(replay(GAME, moved, row))


def test_a_drawn_game_replays_to_its_draw_and_a_draw_recorded_as_a_win_is_refused():
    trace = drawnAndWon()
    drawn, won = trace.games
    assert len(list(replay(TICTACTOE, trace, drawn))) == 9
    with pytest.raises(ValueError, match=f"{DRAW} won, not cross"):
        list(replay(TICTACTOE, trace, replace(drawn, winner="cross")))
    with pytest.raises(ValueError, match=f"cross won, not {DRAW}"):
        list(replay(TICTACTOE, trace, replace(won, winner=DRAW)))
