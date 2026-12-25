from collections.abc import Mapping
from typing import Any

from connectfour.connect_four_env import ConnectFourEnv
from connectfour.connect_four_side import ConnectFourSide
from thoth.core.game_registry import GAMES
from thoth.core.metrics import WIN
from thoth.core.outcome_rewards import OutcomeRewards
from thoth.core.reward_options import RewardOptions
from thoth.core.reward_settings import RewardSettings
from thoth.core.side import Side
from thoth.core.turn_based_env import TurnBasedEnv
from thoth.core.warm_up import WarmUp

GAME_EPISODE = "game"  # its one episode: the whole game
# a warm-up's recording of its teacher: a game is about 10 decisions a seat, so about 300 games
WARM_UP = WarmUp(decisions=3_000)


@GAMES.register
class ConnectFourGame:
    """Connect Four as the trainer sees it (core.game.Game): PettingZoo's
    connect_four_v3, a symmetric game (either seat sees and plays the board
    alike: one player for both), which a full board draws. One episode, the
    whole game; learners measured by their win rate (a draw counting half);
    rewarded by the outcome alone (OutcomeRewards); flat networks (no graph)."""

    name = "connect_four"
    version = 1  # how it plays out (core.game.Game.version)
    sides: tuple[ConnectFourSide, ConnectFourSide] = (ConnectFourSide.red, ConnectFourSide.yellow)
    symmetric = True  # one player for either seat
    episodes: tuple[str, ...] = (GAME_EPISODE,)
    metrics: tuple[str, ...] = (WIN,)

    def side(self, name: str) -> ConnectFourSide:
        return ConnectFourSide(name)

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
        """Every move drops a piece."""
        return "drop"

    def env(self, episode: str, reads: frozenset[str], rewards: RewardSettings | None = None) -> ConnectFourEnv:
        if rewards is not None and not isinstance(rewards, OutcomeRewards):
            raise TypeError(f"Connect Four's rewards are OutcomeRewards, not {type(rewards).__name__}")
        if episode != GAME_EPISODE:
            raise ValueError(f"no episode {episode!r}; Connect Four has one, {GAME_EPISODE}")
        return ConnectFourEnv(rewards)
