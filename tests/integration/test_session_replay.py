"""Traced Whitechapel games watched again in a play session (the UI's replay,
doc/telemetry.md "Replay in the UI"): recorded through the game's env, then
played by a session from the recorded seed with a RecordedPolicy in each
seat. The session's engine must play the env's game: the same commands, the
same winner. The golden games' seeds and bots, and a few more, whole games
and first nights."""

import random

import pytest

from whitechapel.core.policy_registry import POLICIES
from whitechapel.core.testing.bounded import steps
from whitechapel.core.testing.present import present
from whitechapel.env.commands.command import Command
from whitechapel.env.rl.env import MAX_STEPS
from whitechapel.env.rl.episode import Episode
from whitechapel.env.rl.side import Side
from whitechapel.env.rl.whitechapel_game import WhitechapelGame
from whitechapel.env.testing.replay import GAMES
from whitechapel.play import Seating, Session
from whitechapel.telemetry.recorded_policy import RecordedPolicy
from whitechapel.telemetry.recorder import Recorder
from whitechapel.telemetry.trace import Trace

GAME = WhitechapelGame()
MORE = [(11, "evasive", "heuristic"), (12, "shortest_path", "random")]  # (seed, Jack, police)
PLAYED = [(*game, episode) for game in GAMES + MORE for episode in (Episode.game, Episode.night)]


def traced(seed: int, jack: str, police: str, episode: Episode) -> tuple[Trace, list[Command]]:
    """A game the bots play through a recorder around the game's env: its trace, and the commands the env applied."""
    reads = frozenset().union(*(GAME.observationReads(side) for side in GAME.sides))
    env = GAME.env(episode.value, reads)
    recording = Recorder(env, GAME, episode.value, lambda: {"jack": jack, "police": police})
    players = {Side.jack: POLICIES.make(Side.jack, jack), Side.police: POLICIES.make(Side.police, police)}
    recording.reset(seed=seed)
    rng = random.Random(seed)
    for player in players.values():
        player.startEpisode(rng)
    applied = []
    for _ in steps(MAX_STEPS + 1):
        if all(env.terminations.values()):
            break
        action = players[env.agent_selection].act(env, rng)
        applied.append(env.view.legalCommands()[action])
        recording.step(action)
    return recording.trace, applied


def replayed(trace: Trace) -> Session:
    """The trace's one game watched in a session, its recorded moves in each seat, to its end."""
    [row] = trace.games
    seating = Seating.watch(RecordedPolicy(Side.jack, trace, row), RecordedPolicy(Side.police, trace, row))
    session = Session(seating, row.seed, singleNight=Episode(row.episode).singleNight)
    session.advance(limit=MAX_STEPS + 1)
    return session


@pytest.mark.parametrize(("seed", "jack", "police", "episode"), PLAYED)
def test_a_session_plays_a_traced_game_as_the_env_played_it(seed, jack, police, episode):
    trace, applied = traced(seed, jack, police, episode)
    session = replayed(trace)
    assert session.over and session.played == len(trace.decisions)
    assert session.history == applied
    winner = Side.jack if present(session.outcome).jackWon else Side.police
    assert winner.value == trace.games[0].winner


def test_every_recorded_move_is_played():
    trace, _ = traced(*GAMES[0], Episode.game)
    session = replayed(trace)
    seats = [session.policies[side] for side in Side]
    assert all(isinstance(seat, RecordedPolicy) and seat.played == len(seat.moves) for seat in seats)
    assert sum(len(seat.moves) for seat in seats if isinstance(seat, RecordedPolicy)) == len(trace.decisions)
