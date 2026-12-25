"""The viewer's logic (connectfour/viewer.py), headless: watching steps on,
a replay goes back and forth, and a person's column is played and answered."""

import argparse

import pytest

from connectfour.connect_four_game import ConnectFourGame
from connectfour.connect_four_side import ConnectFourSide
from connectfour.viewer import GRID_SHARE, Viewer, columnAt, parseArgs, playerOf, viewerOf
from thoth.core.play_episode import playEpisode
from thoth.telemetry.recorder import Recorder
from thoth.telemetry.trace_files import writeTrace

RED, YELLOW = ConnectFourSide.red, ConnectFourSide.yellow


def watching(seed: int = 0) -> Viewer:
    return Viewer({RED: playerOf(RED, "greedy"), YELLOW: playerOf(YELLOW, "random")}, seed=seed)


def test_watching_plays_a_move_at_each_step_until_the_game_ends():
    viewer = watching()
    for move in range(42):
        if not viewer.forward():
            break
        assert viewer.shown == len(viewer.moves) == move + 1
    assert viewer.over and not viewer.forward() and viewer.status() in ("red won", "yellow won", "a draw")


def test_going_back_and_on_shows_the_same_game_and_chooses_no_new_moves():
    viewer = watching(seed=3)
    for _ in range(6):
        viewer.forward()
    played, board = list(viewer.moves), viewer.env.cells()
    assert viewer.back() and viewer.back() and viewer.shown == 4 and viewer.moves == played
    assert viewer.env.cells() != board
    assert viewer.forward() and viewer.forward() and viewer.env.cells() == board and viewer.moves == played


def test_a_replay_shows_the_traced_game_back_and_forth(tmp_path):
    game = ConnectFourGame()
    recorder = Recorder(game.env("game", frozenset()), game, "game", lambda: {"red": "greedy", "yellow": "random"})
    recorder.trace.name = "eval-0"
    playEpisode(recorder, {RED: playerOf(RED, "greedy"), YELLOW: playerOf(YELLOW, "random")}, seed=5)
    writeTrace(recorder.trace, tmp_path / "eval-0")
    viewer = viewerOf(parseArgs(["--replay", str(tmp_path / "eval-0"), "--game", "0"]))
    moves = [decision.action for decision in recorder.trace.decisions]
    assert viewer.moves == moves and viewer.shown == 0
    while viewer.forward():
        pass
    assert viewer.shown == len(moves) and viewer.over
    winner = recorder.trace.games[0].winner
    assert viewer.status() == ("a draw" if winner == "draw" else f"{winner} won")
    while viewer.back():
        pass
    assert viewer.shown == 0 and all(cell == 0 for cell in viewer.env.cells())
    assert not viewer.drop(3)  # nobody plays a replay


def test_playing_a_seat_drops_the_chosen_column_and_the_other_seat_answers():
    viewer = viewerOf(argparse.Namespace(replay=None, red="greedy", yellow="random", play="red", seed=1))
    assert viewer.personPlays(RED) and not viewer.forward()  # the person's turn: nothing to play for them
    assert viewer.drop(3) and viewer.moves == [3] and viewer.toMove == YELLOW
    assert not viewer.drop(4)  # yellow's turn: the player's
    assert viewer.forward() and len(viewer.moves) == 2 and viewer.toMove == RED


def test_a_full_column_is_refused():
    viewer = Viewer({RED: None, YELLOW: None})  # two people at the window
    assert all(viewer.drop(0) for _ in range(6)) and not viewer.drop(0) and viewer.drop(1)


def test_a_dropped_piece_after_going_back_replaces_the_moves_after_it():
    viewer = viewerOf(argparse.Namespace(replay=None, red="greedy", yellow="random", play="red", seed=1))
    viewer.drop(0)
    viewer.forward()
    viewer.drop(1)
    viewer.forward()
    viewer.back()
    viewer.back()
    assert viewer.drop(6) and viewer.moves[:3] == [0, viewer.moves[1], 6] and len(viewer.moves) == 3


@pytest.mark.parametrize(("share", "column"), [(0.0, 0), (0.5, 3), (0.999, 6)])
def test_a_click_names_the_column_under_it(share, column):
    width = 891  # PettingZoo's board at its default scale
    margin = width * (1 - GRID_SHARE) / 2
    assert columnAt(margin + share * width * GRID_SHARE, width) == column
    assert columnAt(0, width) == 0 and columnAt(width, width) == 6  # the margins: the nearest column
