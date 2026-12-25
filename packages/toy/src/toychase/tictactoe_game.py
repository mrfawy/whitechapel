from collections.abc import Mapping
from typing import Any

from thoth.core.game_registry import GAMES
from thoth.core.metrics import WIN
from thoth.core.outcome_rewards import OutcomeRewards
from thoth.core.reward_options import RewardOptions
from thoth.core.reward_settings import RewardSettings
from thoth.core.side import Side
from thoth.core.turn_based_env import TurnBasedEnv
from thoth.core.warm_up import WarmUp
from toychase.tictactoe_env import TicTacToeEnv
from toychase.tictactoe_side import TicTacToeSide

GAME_EPISODE = "game"  # its one episode: the whole game
WARM_UP = WarmUp(decisions=200)


@GAMES.register
class TicTacToeGame:
    """The toy tic-tac-toe as the trainer sees it (core.game.Game): a
    symmetric game, whose seats are alike, that can end in a draw, for the
    framework's tests of both. One episode, the whole game; learners measured
    by their win rate; rewarded by the outcome alone (OutcomeRewards); flat
    networks (no graph)."""

    name = "tictactoe"
    version = 1  # how it plays out (core.game.Game.version)
    sides: tuple[TicTacToeSide, TicTacToeSide] = (TicTacToeSide.cross, TicTacToeSide.nought)
    symmetric = True  # one player for either seat
    episodes: tuple[str, ...] = (GAME_EPISODE,)
    metrics: tuple[str, ...] = (WIN,)

    def side(self, name: str) -> TicTacToeSide:
        return TicTacToeSide(name)

    def warmUp(self, side: Side) -> WarmUp:
        return WARM_UP

    def observationReads(self, side: Side) -> frozenset[str]:
        return frozenset()

    def graph(self, side: Side) -> None:
        return None

    def defaultRewards(self) -> OutcomeRewards:
        return OutcomeRewards()

    def rewardOptions(self) -> RewardOptions:
        return OutcomeRewards.options()

    def rewardsFor(self, side: Side, settings: Mapping[str, Any]) -> OutcomeRewards:
        return OutcomeRewards.forSide(side, settings)

    def actionKind(self, env: TurnBasedEnv, side: Side, action: int) -> str:
        """Every move marks a cell."""
        return "mark"

    def env(self, episode: str, reads: frozenset[str], rewards: RewardSettings | None = None) -> TicTacToeEnv:
        if rewards is not None and not isinstance(rewards, OutcomeRewards):
            raise TypeError(f"tic-tac-toe's rewards are OutcomeRewards, not {type(rewards).__name__}")
        if episode != GAME_EPISODE:
            raise ValueError(f"no episode {episode!r}; tic-tac-toe has one, {GAME_EPISODE}")
        return TicTacToeEnv(rewards)
