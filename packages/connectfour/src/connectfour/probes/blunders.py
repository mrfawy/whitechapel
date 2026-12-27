from connectfour.connect_four_env import ConnectFourEnv
from connectfour.probes.blunder_tally import BlunderTally
from connectfour.probes.blunders_result import BlundersResult
from thoth.telemetry.probe import Probe
from thoth.telemetry.probe_context import ProbeContext
from thoth.telemetry.probe_registry import PROBES
from thoth.telemetry.trace_positions import positions


@PROBES.register("blunders")
class Blunders(Probe):
    """How often each player misses a win or a block, hands over a win, misses
    a fork or allows one, each when it had a better drop, and how often it faces a fork.

    Every game of the trace is played again, and each decision is judged one
    and two moves ahead from the mover's own board (probes/blunder_tally.py),
    by the player that made it, in either seat; no player is asked."""

    result = BlundersResult

    def measure(self, context: ProbeContext) -> BlundersResult:
        tallies: dict[str, BlunderTally] = {}
        for row in context.trace.games:
            for position in positions(context, row):
                env = position.env
                if not isinstance(env, ConnectFourEnv):
                    raise TypeError(f"not a Connect Four env: {type(env).__name__}")
                player = row.players[position.side.value]
                board = env.sideView(env.sideToMove()).board
                tallies.setdefault(player, BlunderTally()).see(board, env.legalActions(), position.decision.action)
        players = {player: tally.counts() for player, tally in sorted(tallies.items())}
        return BlundersResult(**self.resultFields(context), players=players)
