"""The telemetry tests' own probes (doc/guidelines.md: a folder of helpers that re-exports them)."""

from packages.telemetry.tests.fakes.decisions import Decisions
from packages.telemetry.tests.fakes.decisions_options import DecisionsOptions
from packages.telemetry.tests.fakes.games import Games
from packages.telemetry.tests.fakes.probes import fakeProbes

__all__ = ["Decisions", "DecisionsOptions", "Games", "fakeProbes"]
