import random
from collections import Counter
from collections.abc import Sequence

from thoth.core.policy import Policy
from thoth.core.turn_based_env import TurnBasedEnv
from thoth.probes.agreement_options import AgreementOptions
from thoth.probes.agreement_result import AgreementResult
from thoth.probes.learner import Learner
from thoth.telemetry.game_row import GameRow
from thoth.telemetry.probe import Probe
from thoth.telemetry.probe_context import ProbeContext
from thoth.telemetry.probe_registry import PROBES
from thoth.telemetry.trace_positions import positions


@PROBES.register("agreement")
class Agreement(Probe):
    """How often the learner picks the same move as each of the given players, at
    the learner's own positions.

    The learner is the trace's (probes/learner.py), and its move at each of its
    positions the recorded one. Each player is made for the learner's seat,
    starts each game as a player does, and is asked its likeliest move there
    (`topActions(env, 1, rng)`), with a generator seeded from the game's seed
    and the decision's step, so the probe answers the same every time. A bot
    that keeps a memory of the game sees the learner's moves, not its own."""

    options = AgreementOptions
    result = AgreementResult

    def measure(self, context: ProbeContext) -> AgreementResult:
        learner = Learner.of(context.trace, context.game)
        specs = self.settings.players
        agreeing: Counter[str] = Counter()
        positions = sum(_agreeing(context, row, learner, specs, agreeing) for row in context.trace.games)
        shares = {spec: agreeing[spec] / positions if positions else 0.0 for spec in specs}
        return AgreementResult(
            **self.resultFields(context),
            side=learner.side.value,
            learner=learner.spec,
            positions=positions,
            agreement=shares,
        )


def _agreeing(
    context: ProbeContext, row: GameRow, learner: Learner, specs: Sequence[str], agreeing: Counter[str]
) -> int:
    """One game's positions of the learner: each player (made for the seat the
    learner played) that would play the recorded move counted in `agreeing`;
    how many positions there were."""
    seat = learner.seatIn(row)
    players = {spec: context.player(seat, spec) for spec in specs}
    for player in players.values():
        player.startEpisode(random.Random(row.seed))
    reads = frozenset[str]().union(*(player.reads for player in players.values()))
    asked = 0
    for position in positions(context, row, side=seat, reads=reads):
        asked += 1
        seed = f"{row.seed}/{position.decision.step}"  # the position's own generator, the same for every player
        choices = {spec: _likeliest(player, position.env, seed) for spec, player in players.items()}
        agreeing.update(spec for spec, action in choices.items() if action == position.decision.action)
    return asked


def _likeliest(player: Policy, env: TurnBasedEnv, seed: str) -> int:
    """The player's likeliest move at the position, drawing (a bot) from a generator seeded with `seed`."""
    ((action, _),) = player.topActions(env, 1, random.Random(seed))
    return action
