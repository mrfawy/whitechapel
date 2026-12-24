"""A registry of the tests' own probes, apart from PROBES, so that what the
installed packages register is never mixed with them."""

from packages.telemetry.tests.fakes.decisions import Decisions
from packages.telemetry.tests.fakes.games import Games
from whitechapel.telemetry.probe_registry import ProbeRegistry


def fakeProbes() -> ProbeRegistry:
    """A new registry holding the tests' probes: decisions (with settings) and games."""
    probes = ProbeRegistry()
    probes.register("decisions")(Decisions)
    probes.register("games")(Games)
    return probes
