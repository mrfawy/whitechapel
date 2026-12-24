from collections.abc import Iterator

from whitechapel.core.game import Game
from whitechapel.core.policy import Policy
from whitechapel.core.policy_registry import POLICIES
from whitechapel.core.reward_settings import RewardSettings
from whitechapel.core.side import Side
from whitechapel.core.turn_based_env import TurnBasedEnv
from whitechapel.telemetry.game_row import GameRow
from whitechapel.telemetry.replay import replay
from whitechapel.telemetry.trace import Trace


class BotContext:
    """A ProbeContext (telemetry/probe_context.py) for tests without torch: the
    trace replayed in its game, and its players the game's bots, by name
    (core/policy_registry.py), each made once per side and name."""

    def __init__(self, trace: Trace, game: Game):
        self.trace, self.game = trace, game
        self.made: dict[tuple[str, str], Policy] = {}

    def replay(
        self, gameRow: GameRow, *, reads: frozenset[str] = frozenset(), rewards: RewardSettings | None = None
    ) -> Iterator[TurnBasedEnv]:
        return replay(self.game, self.trace, gameRow, reads=reads, rewards=rewards)

    def player(self, side: Side, spec: str) -> Policy:
        key = (side.value, spec)
        if key not in self.made:
            self.made[key] = POLICIES.make(side, spec)
        return self.made[key]
