from collections import Counter

from whitechapel.probes.kinds_result import KindsResult
from whitechapel.telemetry.probe import Probe
from whitechapel.telemetry.probe_context import ProbeContext
from whitechapel.telemetry.probe_registry import PROBES
from whitechapel.telemetry.trace_positions import positions


@PROBES.register("kinds")
class Kinds(Probe):
    """How many decisions of each kind each side makes per game (`Game.actionKind`).

    Every game of the trace is played again, and the game names the kind of
    each recorded move at its position (Whitechapel's police: move, search,
    arrest); no player is asked."""

    result = KindsResult

    def measure(self, context: ProbeContext) -> KindsResult:
        game, games = context.game, context.trace.games
        counts: dict[str, Counter[str]] = {side.value: Counter() for side in game.sides}
        for row in games:
            for position in positions(context, row):
                kind = game.actionKind(position.env, position.side, position.decision.action)
                counts[position.side.value][kind] += 1
        kinds = {side: _perGame(counted, len(games)) for side, counted in counts.items()}
        return KindsResult(**self.resultFields(context), games=len(games), kinds=kinds)


def _perGame(counted: Counter[str], games: int) -> dict[str, float]:
    """Each kind's decisions per game, the kinds in alphabetical order."""
    return {kind: decisions / games for kind, decisions in sorted(counted.items())}
