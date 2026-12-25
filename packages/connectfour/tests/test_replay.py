"""A traced Connect Four game played again (telemetry's recorder and replay):
the game has no random part, so its seed and moves rebuild every position."""

import numpy as np

from connectfour.connect_four_game import ConnectFourGame
from connectfour.connect_four_side import ConnectFourSide
from thoth.core.observation_keys import OBSERVATION
from thoth.core.play_episode import playEpisode
from thoth.core.policy_registry import POLICIES
from thoth.telemetry.recorder import Recorder
from thoth.telemetry.replay import replay

GAME = ConnectFourGame()
PLAYERS = {"red": "greedy", "yellow": "random"}


def test_a_traced_game_replays_position_by_position_to_its_end():
    recorder = Recorder(GAME.env("game", frozenset()), GAME, "game", lambda: PLAYERS)
    players = {seat: POLICIES.make(seat, PLAYERS[seat.value]) for seat in GAME.sides}
    boards = []

    def seen(env, side: ConnectFourSide) -> None:
        boards.append(env.observe(side)[OBSERVATION]["board"].copy())

    for seed in (4, 9):
        playEpisode(recorder, players, seed, seen)
    trace = recorder.trace
    replayed = []
    for row in trace.games:
        replayed += [env.observe(env.agent_selection)[OBSERVATION]["board"].copy() for env in replay(GAME, trace, row)]
    assert len(replayed) == len(boards) == len(trace.decisions)
    assert all(np.array_equal(one, other) for one, other in zip(replayed, boards, strict=True))
    assert {row.winner for row in trace.games} <= {"red", "yellow", "draw"}
