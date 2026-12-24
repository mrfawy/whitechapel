"""Whitechapel's games traced and replayed (telemetry with the game: the game's
own tests use no telemetry). The golden games' seeds and bots: whole games,
with the night rewards and the shaping of Whitechapel's default rewards."""

import hashlib
import random
from typing import Any

import pytest

from whitechapel.core.policy_registry import POLICIES
from whitechapel.core.testing.bounded import steps
from whitechapel.env.rl.env import MAX_STEPS
from whitechapel.env.rl.side import Side
from whitechapel.env.rl.whitechapel_game import WhitechapelGame
from whitechapel.env.testing.replay import GAMES, digest
from whitechapel.env.testing.replay import replay as goldenGame
from whitechapel.telemetry.recorder import Recorder
from whitechapel.telemetry.replay import replay
from whitechapel.telemetry.trace import Trace

GAME = WhitechapelGame()
EPISODE = "game"
TRACED = GAMES[:2]  # (seed, Jack, police)


def position(env: Any) -> tuple[str, str]:
    """The side to move and a digest of its observation and of the rewards of the step before."""
    side = env.agent_selection
    h = hashlib.sha256()
    digest(env.observe(side), h)
    h.update(repr(sorted((s.value, reward) for s, reward in env.rewards.items())).encode())
    return side.value, h.hexdigest()


def traced(seed: int, jack: str, police: str) -> tuple[Trace, list[tuple[str, str]], list[int]]:
    """A golden game played through a recorder, as the golden replay plays it: its trace, its positions, its moves."""
    reads = frozenset().union(*(GAME.observationReads(side) for side in GAME.sides))
    recording = Recorder(GAME.env(EPISODE, reads), GAME, EPISODE, lambda: {"jack": jack, "police": police})
    players = {Side.jack: POLICIES.make(Side.jack, jack), Side.police: POLICIES.make(Side.police, police)}
    recording.reset(seed=seed)
    rng = random.Random(seed)
    for player in players.values():
        player.startEpisode(rng)
    env, positions, moves = recording.recorded, [], []
    for _ in steps(MAX_STEPS + 1):
        if all(env.terminations.values()):
            break
        positions.append(position(env))
        moves.append(players[env.agent_selection].act(env, rng))
        recording.step(moves[-1])
    return recording.trace, positions, moves


@pytest.mark.parametrize(("seed", "jack", "police"), TRACED)
def test_a_whitechapel_game_plays_the_same_through_a_recorder(seed, jack, police):
    trace, _, moves = traced(seed, jack, police)
    golden = goldenGame(seed, jack, police)
    assert moves == golden["actions"] and [d.action for d in trace.decisions] == golden["actions"]
    [row] = trace.games
    assert (row.seed, row.episode, row.players) == (seed, EPISODE, {"jack": jack, "police": police})


@pytest.mark.parametrize(("seed", "jack", "police"), TRACED)
def test_a_traced_whitechapel_game_replays_every_position_exactly(seed, jack, police):
    trace, positions, _ = traced(seed, jack, police)
    assert [position(env) for env in replay(GAME, trace, trace.games[0])] == positions
