from collections.abc import Iterator
from typing import Protocol

from whitechapel.core.game import Game
from whitechapel.core.policy import Policy
from whitechapel.core.reward_settings import RewardSettings
from whitechapel.core.side import Side
from whitechapel.core.turn_based_env import TurnBasedEnv
from whitechapel.telemetry.game_row import GameRow
from whitechapel.telemetry.trace import Trace


class ProbeContext(Protocol):
    """What a probe may use (doc/telemetry.md, "Probes"): the trace, its game,
    each traced game played again, and the players it may ask about a
    position. A probe reaches networks only through `player`, so the
    framework and any game's probes need no torch: the `probe` command's
    context (probes/trace_context.py) makes checkpoints into players, a
    test's (telemetry/testing/bot_context.py) bots only."""

    @property
    def trace(self) -> Trace: ...

    @property
    def game(self) -> Game: ...

    def replay(
        self, gameRow: GameRow, *, reads: frozenset[str] = frozenset(), rewards: RewardSettings | None = None
    ) -> Iterator[TurnBasedEnv]:
        """The game's env at each of its decisions, before the move
        (telemetry/replay.py), running what `reads` names too (the players to be
        asked: `Policy.reads`), its rewards by `rewards` (None: the game's defaults)."""
        ...

    def player(self, side: Side, spec: str) -> Policy:
        """The player a spec names for `side`: a bot's name, a checkpoint's path
        (relative to the root, as traces write them); made once per side and spec."""
        ...
