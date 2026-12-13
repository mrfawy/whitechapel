import argparse
from typing import Any, Protocol

from pettingzoo import AECEnv

from whitechapel.core.episode_end import EpisodeEnd
from whitechapel.core.graph_spec import GraphSpec
from whitechapel.core.policy import Policy
from whitechapel.core.reward_settings import RewardSettings
from whitechapel.core.side import Side
from whitechapel.core.warm_up import WarmUp


class Game(Protocol):
    """A two-sided, turn-based game as the trainer sees it: its sides, its
    scripted policies, its environment (PettingZoo AEC), and how an episode
    ended. The trainer (train/) knows games only through this, so it trains
    any game that implements it; Whitechapel's is env/rl/whitechapel_game.py.

    A game object is plain and picklable: the trainer sends it to worker processes."""

    @property
    def name(self) -> str: ...

    @property
    def sides(self) -> tuple[Side, Side]:
        """Both sides; the first is the rows of the league's tables."""
        ...

    def side(self, name: str) -> Side:
        """A side by its `value`; ValueError for a name the game doesn't have."""
        ...

    @property
    def episodes(self) -> tuple[str, ...]:
        """What one training episode can be, shortest first; the last is the
        whole game, which matches and the league play (Whitechapel: "night", "game")."""
        ...

    @property
    def metrics(self) -> tuple[str, ...]:
        """The rates a learner can be measured by: core.metrics.WIN first, then
        the game's own (Whitechapel: "arrest")."""
        ...

    def bots(self, side: Side) -> list[str]:
        """The side's scripted policies, by name."""
        ...

    def bot(self, side: Side, name: str) -> Policy:
        """A scripted policy of `side`; ValueError for an unknown name."""
        ...

    def referenceBot(self, side: Side) -> str:
        """The side's sensible scripted policy: the line a network should clear
        in the league's progress plots."""
        ...

    def benchmarkBot(self, side: Side) -> str | None:
        """A scripted policy of the side that knows what the side can't (Whitechapel's
        police: Jack's spot and hideout), by name for `bot`; never one of `bots`, so
        never a player. The league's report measures the side against it, a ceiling;
        None if the side has none."""
        ...

    def warmUp(self, side: Side) -> WarmUp:
        """What the side's new network copies before the league: a sensible bot,
        against some of the other side's."""
        ...

    def observationReads(self, side: Side) -> frozenset[str]:
        """What a policy playing from the side's observation reads (`Policy.reads`)."""
        ...

    def graph(self, side: Side) -> GraphSpec | None:
        """The side's observation as a graph, for graph networks; None: the game's
        observations aren't graphs, and its players get flat networks."""
        ...

    def defaultRewards(self) -> RewardSettings: ...

    def addRewardArguments(self, parser: argparse.ArgumentParser) -> None:
        """The reward settings a training command may change, as options."""
        ...

    def rewardsFrom(self, args: argparse.Namespace) -> RewardSettings:
        """The reward settings the options of `addRewardArguments` ask for."""
        ...

    def env(self, episode: str, reads: frozenset[str], rewards: RewardSettings | None = None) -> AECEnv:
        """A new environment whose episodes are `episode`, running what `reads`
        names (and no more: an optional part costs time), with `rewards`
        (None: `defaultRewards`)."""
        ...

    def episodeEnd(self, info: dict[str, Any]) -> EpisodeEnd:
        """How an episode ended, from a side's info once it is over."""
        ...
