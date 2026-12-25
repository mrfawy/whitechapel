from collections.abc import Mapping
from typing import Any

from thoth.core.game_registry import GAMES
from thoth.core.graph_spec import GraphSpec
from thoth.core.metrics import WIN
from thoth.core.reward_options import RewardOptions
from thoth.core.reward_settings import RewardSettings
from thoth.core.side import Side as AnySide
from thoth.core.turn_based_env import TurnBasedEnv
from thoth.core.warm_up import WarmUp
from whitechapel.env.components.track.belief.belief_settings import BeliefSettings
from whitechapel.env.rl.env import ARREST, WhitechapelEnv
from whitechapel.env.rl.episode import Episode
from whitechapel.env.rl.graph import graphSpec
from whitechapel.env.rl.reads import BELIEF
from whitechapel.env.rl.reward_config import RewardConfig
from whitechapel.env.rl.shared_reward_options import SharedRewardOptions
from whitechapel.env.rl.side import Side
from whitechapel.env.rl.side_reward_options import SideRewardOptions

WARM_UPS = {
    Side.jack: WarmUp(decisions=40_000),
    # the police make ~290 decisions a game, each much like the last
    Side.police: WarmUp(decisions=60_000, keep=0.25),
}


@GAMES.register
class WhitechapelGame:
    """Letters from Whitechapel as the trainer sees it (core.game.Game).

    Episodes are one night or the whole game; learners are measured by their
    win rate or by the arrest rate. The police belief runs when a police network
    plays (it is in their observation) or a scripted policy reads it."""

    name = "whitechapel"
    version = 1  # how it plays out (core.game.Game.version): raised with every re-recording of the golden games
    sides: tuple[Side, Side] = (Side.jack, Side.police)
    symmetric = False  # its sides differ: a population each
    episodes: tuple[str, ...] = tuple(episode.value for episode in Episode)
    metrics: tuple[str, ...] = (WIN, ARREST)

    def side(self, name: str) -> Side:
        return Side(name)

    def warmUp(self, side: AnySide) -> WarmUp:
        return WARM_UPS[Side(side.value)]

    def observationReads(self, side: AnySide) -> frozenset[str]:
        return frozenset({BELIEF}) if Side(side.value) == Side.police else frozenset()

    def graph(self, side: AnySide) -> GraphSpec:
        return graphSpec(Side(side.value))

    def defaultRewards(self) -> RewardConfig:
        return RewardConfig()

    def rewardOptions(self) -> RewardOptions:
        return RewardOptions(shared=SharedRewardOptions, side=SideRewardOptions)

    def rewardsFor(self, side: AnySide, settings: Mapping[str, Any]) -> RewardConfig:
        return RewardConfig.forSide(side, settings)

    def actionKind(self, env: TurnBasedEnv, side: AnySide, action: int) -> str:
        """The police's move, search or arrest; Jack's normal, alley or coach move,
        or on his hideout, declare or stay silent."""
        if not isinstance(env, WhitechapelEnv):
            raise TypeError(f"not a Whitechapel env: {type(env).__name__}")
        if Side(side.value) == Side.police:
            return env.encoding.police.kind(action).value
        jack = env.encoding.jack
        if jack.isMove(action):
            return jack.moveKind(action).value
        return "declare" if action == jack.declare else "silent"

    def env(self, episode: str, reads: frozenset[str], rewards: RewardSettings | None = None) -> WhitechapelEnv:
        if rewards is not None and not isinstance(rewards, RewardConfig):
            raise TypeError(f"Whitechapel's rewards are a RewardConfig, not {type(rewards).__name__}")
        belief = BeliefSettings() if BELIEF in reads else None
        return WhitechapelEnv(Episode(episode), rewardConfig=rewards or RewardConfig(), belief=belief)
