"""Whitechapel's jack-spot probe with a police network that has auxiliary heads
(the probe in env, the network through agents, the context through probes):
its jack_spot head is scored at the same positions as the belief it starts from."""

import pytest
import torch

from whitechapel.agents.checkpoint import Checkpoint
from whitechapel.agents.make_policy import makePolicy
from whitechapel.agents.networks import NetworkSpec
from whitechapel.core.play_episode import playEpisode
from whitechapel.core.policy_registry import POLICIES
from whitechapel.env.rl.probes.jack_spot import JackSpot
from whitechapel.env.rl.side import Side
from whitechapel.env.rl.whitechapel_game import WhitechapelGame
from whitechapel.probes.trace_context import TraceContext
from whitechapel.telemetry.no_options import NoOptions
from whitechapel.telemetry.recorder import Recorder

GAME = WhitechapelGame()
NIGHT = "night"
SEEDS = (1, 2)


@pytest.fixture(scope="module")
def answer(tmp_path_factory):
    """A night per seed of a small new police network with heads against evasive, and the probe's answer."""
    torch.manual_seed(0)
    path = tmp_path_factory.mktemp("run") / "evaluations" / "0.pt"
    spec = NetworkSpec.of("gnn", hidden=8, layers=1, auxiliary=True)
    Checkpoint.new(GAME, Side.police, spec, {"run": "test"}).save(path)
    reads = frozenset[str]().union(*(GAME.observationReads(side) for side in GAME.sides))
    recorder = Recorder(GAME.env(NIGHT, reads), GAME, NIGHT, lambda: {"jack": "evasive", "police": str(path)})
    for seed in SEEDS:
        police = makePolicy(GAME, Side.police, str(path))
        players = {Side.jack: POLICIES.make(Side.jack, "evasive"), Side.police: police}
        playEpisode(recorder, players, seed)
    return JackSpot(NoOptions()).measure(TraceContext(recorder.trace, GAME))


def test_a_police_network_with_heads_has_its_head_scored_where_the_belief_is(answer):
    belief, head = answer.belief, answer.head
    assert belief is not None and head is not None
    assert head["positions"] == belief["positions"] > 0
    assert head["oneOfN"] >= 1 and head["rank"] >= 1
    assert {"head:rank", "head:spots", "head:oneOfN"} <= set(answer.numbers())
