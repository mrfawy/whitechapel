"""The recorder (telemetry/recorder.py): what it keeps of a game, and that it changes none."""

import random

from packages.telemetry.tests.drawn_games import drawnAndWon
from packages.telemetry.tests.toy_games import PLAYERS, plainEnv, play, recorder
from thoth.core.observation_keys import EPISODE_END
from thoth.telemetry.decision_row import DecisionRow
from thoth.telemetry.game_row import DRAW, GameRow
from toychase.toy_side import ToySide


def test_a_finished_game_is_a_row_of_its_seed_players_and_winner_and_a_row_per_move():
    recording = recorder()
    played = play(recording, random.Random(0), seed=4)
    winner = recording.recorded.infos[ToySide.runner][EPISODE_END].winner
    assert recording.trace.games == [GameRow("", 0, 4, "full", PLAYERS, winner.value)]
    assert recording.trace.decisions == [
        DecisionRow(0, step, side, action) for step, (side, action) in enumerate(played.moves)
    ]


def test_a_game_reset_without_a_seed_is_recorded_with_the_seed_the_env_drew():
    recording = recorder()
    rng = random.Random(0)
    play(recording, rng, seed=7)
    play(recording, rng)
    drawn = recording.trace.games[1]
    assert drawn.game == 1 and drawn.seed == recording.recorded.gameSeed() and drawn.seed != 7


def test_a_game_a_reset_cuts_short_leaves_no_rows():
    recording = recorder()
    recording.reset(seed=2)
    recording.step(recording.recorded.legalActions()[0])
    play(recording, random.Random(0), seed=3)
    assert [game.seed for game in recording.trace.games] == [3]
    assert all(d.game == 0 for d in recording.trace.decisions) and recording.trace.decisions[0].step == 0


def test_a_game_plays_the_same_with_a_recorder_or_without():
    # the same seeds, the same bots and generator: every position, legal move and reward the same, also in the games
    # whose seeds the env draws itself
    plain, recording = plainEnv(), recorder()
    rngPlain, rngRecorded = random.Random(5), random.Random(5)
    for seed in (11, None, None, 12, None):
        assert play(plain, rngPlain, seed) == play(recording, rngRecorded, seed)
    assert len(recording.trace.games) == 5


def test_a_drawn_game_is_recorded_with_a_draw_for_its_winner():
    trace = drawnAndWon()
    assert [game.winner for game in trace.games] == [DRAW, "cross"]
    assert [len(trace.decisionsOf(game)) for game in trace.games] == [9, 5]
