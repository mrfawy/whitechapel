from packages.telemetry.tests.fakes.games_result import GamesResult
from thoth.telemetry.probe import Probe
from thoth.telemetry.probe_context import ProbeContext


class Games(Probe):
    """How many games a trace holds: a probe of the tests' own, without settings."""

    result = GamesResult

    def measure(self, context: ProbeContext) -> GamesResult:
        return GamesResult(**self.resultFields(context), games=len(context.trace.games))
