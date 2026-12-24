import random
from collections import Counter

from whitechapel.core.policy import Policy
from whitechapel.core.turn_based_env import TurnBasedEnv
from whitechapel.probes.agreement_options import AgreementOptions
from whitechapel.probes.agreement_result import AgreementResult
from whitechapel.probes.learner import Learner
from whitechapel.telemetry.game_row import GameRow
from whitechapel.telemetry.probe import Probe
from whitechapel.telemetry.probe_context import ProbeContext
from whitechapel.telemetry.probe_registry import PROBES
from whitechapel.telemetry.trace_positions import positions


@PROBES.register("agreement")
class Agreement(Probe):
    """How often the learner picks the same move as each of the given players, at
    the learner's own positions.

    The learner is the trace's (probes/learner.py), and its move at each of its
    positions the recorded one. Each player is made for the learner's side,
    starts each game as a player does, and is asked its likeliest move there
    (`topActions(env, 1, rng)`), with a generator seeded from the game's seed
    and the decision's step, so the probe answers the same every time. A bot
    that keeps a memory of the game sees the learner's moves, not its own."""

    options = AgreementOptions
    result = AgreementResult

    def measure(self, context: ProbeContext) -> AgreementResult:
        learner = Learner.of(context.trace, context.game)
        players = {spec: context.player(learner.side, spec) for spec in self.settings.players}
        agreeing: Counter[str] = Counter()
        positions = sum(_agreeing(context, row, learner, players, agreeing) for row in context.trace.games)
        shares = {spec: agreeing[spec] / positions if positions else 0.0 for spec in players}
        return AgreementResult(
            **self.resultFields(context),
            side=learner.side.value,
            learner=learner.spec,
            positions=positions,
            agreement=shares,
        )


def _agreeing(
    context: ProbeContext, row: GameRow, learner: Learner, players: dict[str, Policy], agreeing: Counter[str]
) -> int:
    """One game's positions of the learner: each player that would play the
    recorded move counted in `agreeing`; how many positions there were."""
    for player in players.values():
        player.startEpisode(random.Random(row.seed))
    reads = frozenset[str]().union(*(player.reads for player in players.values()))
    asked = 0
    for position in positions(context, row, side=learner.side, reads=reads):
        asked += 1
        seed = f"{row.seed}/{position.decision.step}"  # the position's own generator, the same for every player
        choices = {spec: _likeliest(player, position.env, seed) for spec, player in players.items()}
        agreeing.update(spec for spec, action in choices.items() if action == position.decision.action)
    return asked


def _likeliest(player: Policy, env: TurnBasedEnv, seed: str) -> int:
    """The player's likeliest move at the position, drawing (a bot) from a generator seeded with `seed`."""
    ((action, _),) = player.topActions(env, 1, random.Random(seed))
    return action
