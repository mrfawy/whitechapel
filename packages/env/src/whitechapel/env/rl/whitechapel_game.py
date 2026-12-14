from whitechapel.core.game_registry import GAMES
from whitechapel.core.graph_spec import GraphSpec
from whitechapel.core.metrics import WIN
from whitechapel.core.reward_settings import RewardSettings
from whitechapel.core.side import Side as AnySide
from whitechapel.core.warm_up import WarmUp
from whitechapel.env.components.track.belief.belief_settings import BeliefSettings
from whitechapel.env.rl.env import ARREST, WhitechapelEnv
from whitechapel.env.rl.episode import Episode
from whitechapel.env.rl.graph import graphSpec
from whitechapel.env.rl.reads import BELIEF
from whitechapel.env.rl.reward_config import RewardConfig
from whitechapel.env.rl.side import Side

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
    sides: tuple[Side, Side] = (Side.jack, Side.police)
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

    def env(self, episode: str, reads: frozenset[str], rewards: RewardSettings | None = None) -> WhitechapelEnv:
        if rewards is not None and not isinstance(rewards, RewardConfig):
            raise TypeError(f"Whitechapel's rewards are a RewardConfig, not {type(rewards).__name__}")
        tracked = BELIEF in reads
        config = rewards or RewardConfig()
        return WhitechapelEnv(
            singleNight=Episode(episode).singleNight,
            rewardConfig=config if tracked else config.withoutBelief(),  # no belief to shape with
            belief=BeliefSettings() if tracked else None,
        )
