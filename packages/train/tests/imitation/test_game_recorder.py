"""One recorded game of an imitation (train/imitation/game_recorder.py) in a
symmetric game: its player takes either seat, as a learner does in training."""

from thoth.train.imitation.game_recorder import GameRecorder, recordGame
from thoth.train.imitation.recording_plan import RecordingPlan
from toychase.tictactoe_side import TicTacToeSide
from toychase.toy import TICTACTOE

CROSS, NOUGHT = TicTacToeSide.cross, TicTacToeSide.nought
RECORDING = RecordingPlan(CROSS, "random", "random", ("random",), keep=1.0, seed=0)


def test_a_symmetric_games_recording_plays_its_player_from_either_seat():
    seats = [GameRecorder(TICTACTOE, RECORDING, index).seat for index in range(20)]
    assert set(seats) == {CROSS, NOUGHT}


def test_a_recorded_game_keeps_the_decisions_of_the_seat_its_player_took():
    for index in range(6):
        seat = GameRecorder(TICTACTOE, RECORDING, index).seat
        recorded = recordGame(TICTACTOE, RECORDING, index)
        cells = recorded.leaves[("observation", "cells")]
        # at each of the seat's decisions the other seat has as many marks as it (cross) or one more (nought)
        others = cells[:, :, 1].sum(axis=1) - cells[:, :, 0].sum(axis=1)
        assert set(others.tolist()) == ({0.0} if seat == CROSS else {1.0})
