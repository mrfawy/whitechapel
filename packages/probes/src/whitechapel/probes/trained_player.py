from whitechapel.agents.trained_policy import TrainedPolicy
from whitechapel.core.side import Side
from whitechapel.telemetry.probe_context import ProbeContext


def trainedPlayer(context: ProbeContext, side: Side, spec: str, *, probe: str) -> TrainedPolicy:
    """The network a spec names for `side`, as the context makes it; ValueError
    naming `probe` (which asks a network what a bot can't answer) for a bot."""
    player = context.player(side, spec)
    if not isinstance(player, TrainedPolicy):
        raise ValueError(f"the {probe} probe asks a network: {spec} is a bot, not a checkpoint")
    return player
