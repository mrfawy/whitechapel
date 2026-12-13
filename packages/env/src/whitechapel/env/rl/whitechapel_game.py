import argparse
from typing import Any

from whitechapel.core.episode_end import EpisodeEnd
from whitechapel.core.graph_spec import GraphSpec
from whitechapel.core.metrics import WIN
from whitechapel.core.policy import Policy
from whitechapel.core.reward_settings import RewardSettings
from whitechapel.core.side import Side as AnySide
from whitechapel.core.warm_up import WarmUp
from whitechapel.env.rl.env import WhitechapelEnv
from whitechapel.env.rl.episode import Episode
from whitechapel.env.rl.graph import graphSpec
from whitechapel.env.rl.outcome import Outcome
from whitechapel.env.rl.policies import benchmark, make, names
from whitechapel.env.rl.reads import BELIEF
from whitechapel.env.rl.reward_config import RewardConfig
from whitechapel.env.rl.side import Side

ARREST = "arrest"  # the share of games that end in Jack's arrest

WARM_UPS = {
    # the evasive Jack, against police who hunt with the belief and police who don't
    Side.jack: WarmUp("evasive", ("heuristic", "random"), decisions=40_000),
    # the heuristic police, against a Jack who evades, one who heads straight home
    # and one who wanders; they make ~200 decisions a game, each much like the last
    Side.police: WarmUp("heuristic", ("evasive", "shortest_path", "wander"), decisions=60_000, keep=0.25),
}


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

    def bots(self, side: AnySide) -> list[str]:
        return names(Side(side.value))

    def bot(self, side: AnySide, name: str) -> Policy:
        return make(Side(side.value), name)

    def referenceBot(self, side: AnySide) -> str:
        return "evasive" if Side(side.value) == Side.jack else "heuristic"

    def benchmarkBot(self, side: AnySide) -> str | None:
        return benchmark(Side(side.value))

    def warmUp(self, side: AnySide) -> WarmUp:
        return WARM_UPS[Side(side.value)]

    def observationReads(self, side: AnySide) -> frozenset[str]:
        return frozenset({BELIEF}) if Side(side.value) == Side.police else frozenset()

    def graph(self, side: AnySide) -> GraphSpec:
        return graphSpec(Side(side.value))

    def defaultRewards(self) -> RewardConfig:
        return RewardConfig()

    def addRewardArguments(self, parser: argparse.ArgumentParser) -> None:
        rewards = RewardConfig()
        parser.add_argument(
            "--jack-distance",
            type=float,
            default=rewards.jackDistance,
            help="weight of Jack's distance-to-hideout shaping (R5)",
        )
        parser.add_argument(
            "--police-distance",
            type=float,
            default=rewards.policeDistance,
            help="weight of the police's nearest-officer-to-Jack shaping (R5)",
        )

    def rewardsFrom(self, args: argparse.Namespace) -> RewardConfig:
        return RewardConfig(jackDistance=args.jack_distance, policeDistance=args.police_distance)

    def env(self, episode: str, reads: frozenset[str], rewards: RewardSettings | None = None) -> WhitechapelEnv:
        if rewards is not None and not isinstance(rewards, RewardConfig):
            raise TypeError(f"Whitechapel's rewards are a RewardConfig, not {type(rewards).__name__}")
        belief = BELIEF in reads
        config = rewards or RewardConfig()
        return WhitechapelEnv(
            singleNight=Episode(episode).singleNight,
            rewardConfig=config if belief else config.withoutBelief(),  # no belief to shape with
            policeBelief=belief,
        )

    def episodeEnd(self, info: dict[str, Any]) -> EpisodeEnd:
        hits = frozenset({ARREST}) if info["outcome"] == Outcome.JACK_ARRESTED else frozenset()
        return EpisodeEnd(info["winner"], hits)
