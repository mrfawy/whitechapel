from collections import defaultdict
from dataclasses import asdict

from whitechapel.core.reward_settings import RewardSettings
from whitechapel.core.side import Side
from whitechapel.probes.learner import Learner
from whitechapel.probes.reward_parts import RewardParts
from whitechapel.probes.rewards_result import RewardsResult
from whitechapel.probes.run_rewards import runRewards
from whitechapel.probes.trained_player import trainedPlayer
from whitechapel.telemetry.game_row import GameRow
from whitechapel.telemetry.probe import Probe
from whitechapel.telemetry.probe_context import ProbeContext
from whitechapel.telemetry.probe_registry import PROBES
from whitechapel.telemetry.trace_positions import positions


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
            byOpponent[row.players.get(learner.side.opponent.value, "")].append(parts[learner.side.value])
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
