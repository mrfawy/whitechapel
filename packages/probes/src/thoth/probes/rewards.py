from collections import defaultdict
from dataclasses import asdict

from thoth.core.reward_settings import RewardSettings
from thoth.core.side import Side
from thoth.probes.learner import Learner
from thoth.probes.reward_parts import RewardParts
from thoth.probes.rewards_result import RewardsResult
from thoth.probes.run_rewards import runRewards
from thoth.probes.trained_player import trainedPlayer
from thoth.telemetry.game_row import GameRow
from thoth.telemetry.probe import Probe
from thoth.telemetry.probe_context import ProbeContext
from thoth.telemetry.probe_registry import PROBES
from thoth.telemetry.trace_positions import positions


@PROBES.register("rewards")
class Rewards(Probe):
    """How each side's reward per game splits into its outcome, its events and
    its shaping, paid as the learner's run paid it.

    The reward settings are the learner's run's, from its checkpoint
    (probes/run_rewards.py); every game is played again with them, and each
    step's parts summed per game and side. A game's shaping adds up to zero by
    design, so `shapingMoved`, its sizes summed, says how much it moved the
    rewards on the way. The means are per side over the trace's games, and the
    learner's per opponent."""

    result = RewardsResult

    def measure(self, context: ProbeContext) -> RewardsResult:
        learner = Learner.of(context.trace, context.game)
        network = trainedPlayer(context, learner.side, learner.spec, probe=self.name)
        settings = runRewards(context.game, network)
        bySide: dict[str, list[RewardParts]] = defaultdict(list)
        byOpponent: dict[str, list[RewardParts]] = defaultdict(list)
        for row in context.trace.games:
            parts = _gameParts(context, row, settings)
            for side, sideParts in parts.items():
                bySide[side].append(sideParts)
            seat = learner.seatIn(row)
            byOpponent[row.players.get(seat.opponent.value, "")].append(parts[seat.value])
        return RewardsResult(
            **self.resultFields(context),
            side=learner.side.value,
            learner=learner.spec,
            games=len(context.trace.games),
            rewards=asdict(settings),
            perSide={side: _mean(parts) for side, parts in bySide.items()},
            perOpponent={spec: _mean(parts) for spec, parts in byOpponent.items()},
        )


def _gameParts(context: ProbeContext, row: GameRow, settings: RewardSettings) -> dict[str, RewardParts]:
    """Each side's parts over one game, by the side's name: at each position the
    env's infos are the step before's, and after the last, the last step's."""
    parts = {side: RewardParts() for side in context.game.sides}
    env = None
    for position in positions(context, row, rewards=settings):
        env = position.env
        parts = _plusStep(parts, env.infos)
    if env is not None:
        parts = _plusStep(parts, env.infos)
    return {side.value: sideParts for side, sideParts in parts.items()}


def _plusStep(parts: dict[Side, RewardParts], infos: dict) -> dict[Side, RewardParts]:
    """Each side's parts with one step's, as the sides' infos hold them."""
    return {side: sideParts.plus(infos.get(side, {})) for side, sideParts in parts.items()}


def _mean(parts: list[RewardParts]) -> dict[str, float]:
    """The parts' mean, by part."""
    plain = [part.plain() for part in parts]
    return {name: sum(values[name] for values in plain) / len(plain) for name in plain[0]}
