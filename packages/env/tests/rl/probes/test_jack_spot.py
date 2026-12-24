"""The jack-spot probe (env/rl/probes/jack_spot.py): how well the police's
belief locates Jack at their positions; a police player without heads has
no head's figures."""

import pytest

from packages.env.tests.rl.probes.whitechapel_traces import context
from whitechapel.env.rl.probes.jack_spot import JackSpot
from whitechapel.env.rl.side import Side
from whitechapel.telemetry.no_options import NoOptions
from whitechapel.telemetry.probe_registry import PROBES


@pytest.fixture(scope="module")
def answer():
    traced = context()
    return traced, JackSpot(NoOptions()).measure(traced)


def test_the_belief_is_scored_at_every_police_position(answer):
    traced, result = answer
    belief = result.belief
    assert belief is not None
    assert belief["positions"] == sum(decision.side == Side.police.value for decision in traced.trace.decisions)
    assert 1 <= belief["rank"] <= belief["spots"]  # Jack is always among the spots the belief weighs
    assert belief["oneOfN"] >= 1  # exp of a mean -log p: one spot at best


def test_a_police_player_without_heads_has_no_heads_figures(answer):
    _, result = answer
    assert result.head is None
    assert set(result.numbers()) == {"belief:rank", "belief:spots", "belief:oneOfN"}


def test_a_single_nights_figures_are_its_whole(answer):
    _, result = answer
    assert list(result.nights) == ["1"]
    assert result.nights["1"]["belief"] == result.belief


def test_it_is_registered_by_the_env_package():
    assert PROBES.probe("jack-spot") is JackSpot
