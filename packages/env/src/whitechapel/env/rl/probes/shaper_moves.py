from whitechapel.env.rl.env import WhitechapelEnv
from whitechapel.env.rl.probes.shaper_moves_result import ShaperMovesResult
from whitechapel.env.rl.probes.shaper_tally import ShaperTally
from whitechapel.env.rl.side import Side
from whitechapel.telemetry.probe import Probe
from whitechapel.telemetry.probe_context import ProbeContext
from whitechapel.telemetry.probe_registry import PROBES
from whitechapel.telemetry.trace_positions import positions


@PROBES.register("shaper-moves")
class ShaperMoves(Probe):
    """How much each reward shaper's potential moves a decision of its side, and
    how often it moves at all.

    Every registered shaper of each side (env/rl/shaping/), not only the ones
    the trace's games were played with: at each decision of the side, its
    potential at its size, compared with the side's decision before it that
    night (env/rl/probes/shaper_tally.py). The game's default rewards: a
    potential doesn't depend on them."""

    result = ShaperMovesResult

    def measure(self, context: ProbeContext) -> ShaperMovesResult:
        tally = ShaperTally.ofEveryShaper()
        for row in context.trace.games:
            tally.startGame()
            for position in positions(context, row):
                env = position.env
                if not isinstance(env, WhitechapelEnv):
                    raise TypeError(f"not a Whitechapel env: {type(env).__name__}")
                tally.see(Side(position.side.value), env.game)
        return ShaperMovesResult(**self.resultFields(context), shapers=tally.summary())
