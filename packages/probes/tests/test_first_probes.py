"""This package's probes, found by name through its entry point
(telemetry/probe_registry.py), each knowing its name and its question."""

from thoth.probes.agreement import Agreement
from thoth.probes.critic import Critic
from thoth.probes.kinds import Kinds
from thoth.probes.moved import Moved
from thoth.probes.rewards import Rewards
from thoth.telemetry.probe_registry import PROBES

FIRST = {"kinds": Kinds, "moved": Moved, "agreement": Agreement, "rewards": Rewards, "critic": Critic}


def test_the_first_probes_are_found_by_name_and_know_it():
    assert {name: PROBES.probe(name) for name in FIRST} == FIRST
    assert all(PROBES.probe(name).name == name for name in FIRST)


def test_each_has_a_question():
    assert Agreement.question() == (
        "How often the learner picks the same move as each of the given players, at the learner's own positions."
    )
    assert all(probe.question().endswith(".") for probe in FIRST.values())
