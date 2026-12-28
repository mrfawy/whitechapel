"""A traced game watched again on the board (ui/client/replay_choice.py, the
client's --replay), under a headless display: the game as it was played,
stepped, taken back and played again, and a trace it can't replay refused."""

import random
from pathlib import Path

import pygame
import pytest

from thoth.core.default_reads import defaultReads
from thoth.core.policy_registry import POLICIES
from thoth.core.testing.bounded import steps
from thoth.core.testing.present import present
from thoth.telemetry.recorded_policy import RecordedPolicy
from thoth.telemetry.recorder import Recorder
from thoth.telemetry.trace import Trace
from thoth.telemetry.trace_files import gamesFile, writeTrace
from whitechapel.env.rl.env import MAX_STEPS
from whitechapel.env.rl.side import Side
from whitechapel.env.rl.whitechapel_game import WhitechapelGame
from whitechapel.play.testing.sessions import advance
from whitechapel.ui.client.__main__ import chosen, parseArgs
from whitechapel.ui.client.client import Client
from whitechapel.ui.client.key_bindings import KeyBindings
from whitechapel.ui.client.replay_choice import ReplayChoice

GAME = WhitechapelGame()
PLAYERS = {"jack": "evasive", "police": "training/checkpoints/police-run/evaluations/512.pt"}  # as a run names them
BOTS = {Side.jack: "evasive", Side.police: "heuristic"}  # who played them, for the test's trace
SEEDS = (3, 5)
NIGHT = "night"  # the episodes of the test's games: first nights, short to play


def traced(base: Path) -> Trace:
    """Two first nights the bots play through a recorder around the game's env, written at `base`."""
    reads = defaultReads(GAME)
    recording = Recorder(GAME.env(NIGHT, reads), GAME, NIGHT, lambda: PLAYERS)
    recording.trace.name = base.name
    env = recording.recorded
    for seed in SEEDS:
        recording.reset(seed=seed)
        rng = random.Random(seed)
        players = {side: POLICIES.make(side, name) for side, name in BOTS.items()}
        for player in players.values():
            player.startEpisode(rng)
        for _ in steps(MAX_STEPS + 1):
            if all(env.terminations.values()):
                break
            recording.step(players[env.agent_selection].act(env, rng))
    writeTrace(recording.trace, base)
    return recording.trace


def test_the_replay_flags_choose_a_traced_game_with_both_players_in_its_title(tmp_path):
    traced(tmp_path / "eval-512")
    config = str(Path(__file__).resolve().parents[1] / "config" / "play.toml")  # its other keys don't matter
    choice = chosen(parseArgs(["--config", config, "--replay", str(gamesFile(tmp_path / "eval-512")), "--game", "1"]))
    assert isinstance(choice, ReplayChoice) and choice.game.seed == SEEDS[1] and choice.singleNight
    assert choice.title == "replay eval-512, game 1: evasive vs police-run/evaluations/512.pt"


def test_a_replay_plays_the_recorded_moves_from_the_recorded_seed(tmp_path):
    trace = traced(tmp_path / "eval-512")
    session = ReplayChoice.load(tmp_path / "eval-512", 0).newSession()
    assert session.seed == SEEDS[0] and session.seating.watching
    assert all(isinstance(policy, RecordedPolicy) for policy in session.policies.values())
    advance(session)
    assert session.over and session.played == len(trace.decisionsOf(trace.games[0]))
    assert ("jack" if present(session.outcome).jackWon else "police") == trace.games[0].winner


def test_a_replay_on_the_board_steps_back_and_forth_and_ends_as_recorded(tmp_path):
    trace = traced(tmp_path / "eval-512")
    choice = ReplayChoice.load(tmp_path / "eval-512", 1)
    c = Client(choice.newSession, choice.title, KeyBindings.load(), delay=0)
    assert pygame.display.get_caption()[0] == f"Whitechapel: {choice.title}"
    for _ in steps(MAX_STEPS):
        if c.controller.session.played == 2:
            break
        c.controller.tick()
        c.draw()
    c.controller.undo()  # a watched game pauses on undo; stepping plays the move taken back again
    assert c.controller.paused and c.controller.session.played == 1
    c.controller.stepWatch()
    c.controller.togglePause()
    for _ in steps(MAX_STEPS):
        if c.controller.session.over:
            break
        c.controller.tick()
        c.draw()
    assert c.controller.session.played == len(trace.decisionsOf(trace.games[1]))


@pytest.mark.parametrize(
    ("argv", "message"),
    [
        (["--game", "0"], "--game is a game of the trace --replay names"),
        (["--replay", "{tmp}/eval-512"], "--replay needs --game"),
        (["--replay", "{tmp}/eval-512", "--game", "2"], "there is no game 2"),
        (["--replay", "{tmp}/toy", "--game", "0"], "trace toy is of toy, not whitechapel"),
        (["--replay", "{tmp}/newer", "--game", "0"], f"newer is of whitechapel version {GAME.version + 1}"),
    ],
)
def test_a_replay_the_board_cant_play_is_refused(tmp_path, argv, message):
    traced(tmp_path / "eval-512")
    writeTrace(Trace("toy", "toy", 1), tmp_path / "toy")
    writeTrace(Trace("newer", GAME.name, GAME.version + 1), tmp_path / "newer")
    with pytest.raises(ValueError, match=message):
        chosen(parseArgs([argument.format(tmp=tmp_path) for argument in argv]))
