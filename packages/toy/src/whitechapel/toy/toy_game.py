from collections.abc import Mapping
from typing import Any

from whitechapel.core.game_registry import GAMES
from whitechapel.core.graph_spec import GraphSpec
from whitechapel.core.metrics import WIN
from whitechapel.core.reward_options import RewardOptions
from whitechapel.core.reward_settings import RewardSettings
from whitechapel.core.side import Side
from whitechapel.core.turn_based_env import TurnBasedEnv
from whitechapel.core.warm_up import WarmUp
from whitechapel.toy.toy_board import ROUNDS
from whitechapel.toy.toy_env import CATCH, TRAIL, ToyEnv
from whitechapel.toy.toy_graph import graphSpec
from whitechapel.toy.toy_rewards import ToyRewards
from whitechapel.toy.toy_shared_reward_options import ToySharedRewardOptions
from whitechapel.toy.toy_side import ToySide
from whitechapel.toy.toy_side_reward_options import ToySideRewardOptions

WARM_UPS = {
    ToySide.runner: WarmUp(decisions=300),
    ToySide.chaser: WarmUp(decisions=200, keep=0.5),
}


@GAMES.register
class ToyGame:
    """The toy chase as the trainer sees it (core.game.Game): episodes "short"
    and "full", learners measured by their win rate or the catch rate. The
    trail runs when the chaser's observation (a chaser network) or the tracker
    bot reads it."""

    name = "toy"
    version = 1  # how it plays out (core.game.Game.version)
    sides: tuple[ToySide, ToySide] = (ToySide.runner, ToySide.chaser)
    episodes: tuple[str, ...] = tuple(ROUNDS)
    metrics: tuple[str, ...] = (WIN, CATCH)

    def side(self, name: str) -> ToySide:
        return ToySide(name)

    def warmUp(self, side: Side) -> WarmUp:
        return WARM_UPS[ToySide(side.value)]

    def observationReads(self, side: Side) -> frozenset[str]:
        return frozenset({TRAIL}) if ToySide(side.value) == ToySide.chaser else frozenset()

    def graph(self, side: Side) -> GraphSpec:
        return graphSpec(ToySide(side.value))

    def defaultRewards(self) -> ToyRewards:
        return ToyRewards()

    def rewardOptions(self) -> RewardOptions:
        return RewardOptions(shared=ToySharedRewardOptions, side=ToySideRewardOptions)

    def rewardsFor(self, side: Side, settings: Mapping[str, Any]) -> ToyRewards:
        return ToyRewards.forSide(side, settings)

    def actionKind(self, env: TurnBasedEnv, side: Side, action: int) -> str:
        """Every toy action is a move (staying put included)."""
        return "move"

    def env(self, episode: str, reads: frozenset[str], rewards: RewardSettings | None = None) -> ToyEnv:
        if rewards is not None and not isinstance(rewards, ToyRewards):
            raise TypeError(f"the toy game's rewards are ToyRewards, not {type(rewards).__name__}")
        if episode not in ROUNDS:
            raise ValueError(f"no episode {episode!r}; choose from {', '.join(ROUNDS)}")
        return ToyEnv(ROUNDS[episode], trail=TRAIL in reads, rewards=rewards)
