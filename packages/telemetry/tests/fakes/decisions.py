from collections import Counter

from packages.telemetry.tests.fakes.decisions_options import DecisionsOptions
from packages.telemetry.tests.fakes.decisions_result import DecisionsResult
from whitechapel.telemetry.probe import Probe
from whitechapel.telemetry.probe_context import ProbeContext
from whitechapel.telemetry.trace_positions import positions


class Decisions(Probe):
    """How many decisions each side makes per game.

    A probe of the tests' own, which plays every game again (registered only in
    a test's registry, fakes/probes.py)."""

    options = DecisionsOptions
    result = DecisionsResult

    def measure(self, context: ProbeContext) -> DecisionsResult:
        counted = Counter()
        for row in context.trace.games:
            counted.update(position.side.value for position in positions(context, row))
        sides = self.settings.sides or [side.value for side in context.game.sides]
        games = len(context.trace.games) / self.settings.per
        return DecisionsResult(**self.resultFields(context), perGame={side: counted[side] / games for side in sides})
