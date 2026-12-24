"""A traced game's decisions played again, each at its position: what most
probes walk through (telemetry/position.py)."""

from collections.abc import Iterator

from whitechapel.core.reward_settings import RewardSettings
from whitechapel.core.side import Side
from whitechapel.telemetry.game_row import GameRow
from whitechapel.telemetry.position import Position
from whitechapel.telemetry.probe_context import ProbeContext


def positions(
    context: ProbeContext,
    gameRow: GameRow,
    *,
    side: Side | None = None,
    reads: frozenset[str] = frozenset(),
    rewards: RewardSettings | None = None,
) -> Iterator[Position]:
    """The game's decisions in order, each with the env before its move; only
    `side`'s when one is given. The env is the replay's one env: at a position
    its rewards and infos are those of the step before, and once the last
    position is passed, of the game's last step. ValueError when the game
    doesn't replay (telemetry/replay.py)."""
    decisions = context.trace.decisionsOf(gameRow)
    for env, decision in zip(context.replay(gameRow, reads=reads, rewards=rewards), decisions, strict=True):
        if side is None or decision.side == side.value:
            yield Position(gameRow, decision, context.game.side(decision.side), env)
