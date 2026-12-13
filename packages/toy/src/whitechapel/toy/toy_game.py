import argparse
from typing import Any

from whitechapel.core.episode_end import EpisodeEnd
from whitechapel.core.graph_spec import GraphSpec
from whitechapel.core.metrics import WIN
from whitechapel.core.policy import Policy
from whitechapel.core.reward_settings import RewardSettings
from whitechapel.core.side import Side
from whitechapel.core.warm_up import WarmUp
from whitechapel.toy.greedy_bot import GreedyBot
from whitechapel.toy.oracle_bot import OracleBot
from whitechapel.toy.random_bot import RandomBot
from whitechapel.toy.toy_board import ROUNDS
from whitechapel.toy.toy_bot import ToyBot
from whitechapel.toy.toy_env import TRAIL, ToyEnv
from whitechapel.toy.toy_graph import graphSpec
from whitechapel.toy.toy_rewards import ToyRewards
from whitechapel.toy.toy_side import ToySide
from whitechapel.toy.tracker_bot import TrackerBot

CATCH = "catch"  # the share of games the chaser ends by landing on the runner

BOTS: dict[ToySide, dict[str, type[ToyBot]]] = {
    ToySide.runner: {"greedy": GreedyBot, "random": RandomBot},
    ToySide.chaser: {"greedy": GreedyBot, "random": RandomBot, "tracker": TrackerBot},
}

# benchmarks: by name for `bot`, never players (never in `bots`)
BENCHMARKS: dict[ToySide, dict[str, type[ToyBot]]] = {ToySide.runner: {}, ToySide.chaser: {"oracle": OracleBot}}

WARM_UPS = {
    ToySide.runner: WarmUp("greedy", ("greedy", "random"), decisions=300),
    ToySide.chaser: WarmUp("greedy", ("greedy", "random"), decisions=200, keep=0.5),
}


class ToyGame:
    """The toy chase as the trainer sees it (core.game.Game): episodes "short"
    and "full", learners measured by their win rate or the catch rate. The
    trail runs when the chaser's observation (a chaser network) or the tracker
    bot reads it."""

    name = "toy"
    sides: tuple[ToySide, ToySide] = (ToySide.runner, ToySide.chaser)
    episodes: tuple[str, ...] = tuple(ROUNDS)
    metrics: tuple[str, ...] = (WIN, CATCH)

    def side(self, name: str) -> ToySide:
        return ToySide(name)

    def bots(self, side: Side) -> list[str]:
        return sorted(BOTS[ToySide(side.value)])

    def bot(self, side: Side, name: str) -> Policy:
        mine = {**BOTS[ToySide(side.value)], **BENCHMARKS[ToySide(side.value)]}
        if name not in mine:
            raise ValueError(f"no {side.value} bot {name!r}; choose from {sorted(mine)} or a checkpoint .pt")
        return mine[name](ToySide(side.value))

    def referenceBot(self, side: Side) -> str:
        return "greedy"

    def benchmarkBot(self, side: Side) -> str | None:
        return next(iter(BENCHMARKS[ToySide(side.value)]), None)

    def warmUp(self, side: Side) -> WarmUp:
        return WARM_UPS[ToySide(side.value)]

    def observationReads(self, side: Side) -> frozenset[str]:
        return frozenset({TRAIL}) if ToySide(side.value) == ToySide.chaser else frozenset()

    def graph(self, side: Side) -> GraphSpec:
        return graphSpec(ToySide(side.value))

    def defaultRewards(self) -> ToyRewards:
        return ToyRewards()

    def addRewardArguments(self, parser: argparse.ArgumentParser) -> None:
        parser.add_argument(
            "--runner-distance",
            type=float,
            default=ToyRewards().runnerDistance,
            help="weight of the runner's distance-home shaping",
        )

    def rewardsFrom(self, args: argparse.Namespace) -> ToyRewards:
        return ToyRewards(runnerDistance=args.runner_distance)

    def env(self, episode: str, reads: frozenset[str], rewards: RewardSettings | None = None) -> ToyEnv:
        if rewards is not None and not isinstance(rewards, ToyRewards):
            raise TypeError(f"the toy game's rewards are ToyRewards, not {type(rewards).__name__}")
        if episode not in ROUNDS:
            raise ValueError(f"no episode {episode!r}; choose from {', '.join(ROUNDS)}")
        return ToyEnv(ROUNDS[episode], TRAIL in reads, rewards)

    def episodeEnd(self, info: dict[str, Any]) -> EpisodeEnd:
        return EpisodeEnd(info["winner"], frozenset({CATCH}) if info["caught"] else frozenset())
