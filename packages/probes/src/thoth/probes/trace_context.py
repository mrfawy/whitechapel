from collections.abc import Iterator

from thoth.agents.make_policy import makePolicy
from thoth.core.game import Game
from thoth.core.game_registry import GAMES
from thoth.core.policy import Policy
from thoth.core.reward_settings import RewardSettings
from thoth.core.side import Side
from thoth.core.turn_based_env import TurnBasedEnv
from thoth.telemetry.game_row import GameRow
from thoth.telemetry.replay import checkVersion, replay
from thoth.telemetry.trace import Trace


class TraceContext:
    """The `probe` command's ProbeContext (telemetry/probe_context.py): a trace
    of a game at its version, with games in it (ValueError otherwise), replayed
    in that game, and its players made by agents.makePolicy, so a checkpoint is
    a network to ask, each made once per side and spec."""

    def __init__(self, trace: Trace, game: Game):
        checkVersion(game, trace)
        if not trace.games:
            raise ValueError(f"trace {trace.name} has no games to probe")
        self.trace, self.game = trace, game
        self._players: dict[tuple[str, str], Policy] = {}

    @classmethod
    def of(cls, trace: Trace) -> "TraceContext":
        """The context of a trace, with the game it names (`GAMES`)."""
        return cls(trace, GAMES.load(trace.game))

    def replay(
        self, gameRow: GameRow, *, reads: frozenset[str] = frozenset(), rewards: RewardSettings | None = None
    ) -> Iterator[TurnBasedEnv]:
        return replay(self.game, self.trace, gameRow, reads=reads, rewards=rewards)

    def player(self, side: Side, spec: str) -> Policy:
        key = (side.value, spec)
        if key not in self._players:
            self._players[key] = makePolicy(self.game, side, spec)
        return self._players[key]
