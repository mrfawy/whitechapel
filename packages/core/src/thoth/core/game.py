from collections.abc import Mapping
from typing import Any, Protocol

from thoth.core.graph_spec import GraphSpec
from thoth.core.reward_options import RewardOptions
from thoth.core.reward_settings import RewardSettings
from thoth.core.side import Side
from thoth.core.turn_based_env import TurnBasedEnv
from thoth.core.warm_up import WarmUp


class Game(Protocol):
    """A two-sided, turn-based game as the trainer sees it: its sides, its
    environment (PettingZoo AEC), and how an episode ended (a win, or a draw
    in a game that has them). The trainer (train/)
    knows games only through this, so it trains any game that implements it;
    Whitechapel's is env/rl/whitechapel_game.py. Its scripted policies register
    themselves by name (core/policy_registry.py) when its package is imported.

    A game object is plain and picklable: the trainer sends it to worker processes."""

    @property
    def name(self) -> str: ...

    @property
    def version(self) -> int:
        """The version of how the game plays out: raised by every change after
        which the same seed and the same moves no longer make the same game (a
        rule, a random draw, a set-up), the change that would need the game's
        golden games recorded again. A game's trace keeps
        it, and a replay refuses a trace of another version (telemetry/replay.py)."""
        ...

    @property
    def sides(self) -> tuple[Side, Side]:
        """Both sides; the first is the rows of the league's tables."""
        ...

    @property
    def symmetric(self) -> bool:
        """Whether its two sides are seats alike (Connect Four's): the same
        moves, observations and rewards from either, the first to move aside.
        Then one player plays both seats, a run trains its side's network from
        either and a league keeps one population of the first seat
        (core/seats.py). False for a game whose sides differ (Whitechapel's)."""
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

    def warmUp(self, side: Side) -> WarmUp:
        """How an imitate run (a warm-up) records the side's teacher: the game
        knows how many of its decisions make a recording, and how alike they
        are (the teacher itself, and whom it plays, are the config's)."""
        ...

    def observationReads(self, side: Side) -> frozenset[str]:
        """What a policy playing from the side's observation reads (`Policy.reads`)."""
        ...

    def graph(self, side: Side) -> GraphSpec | None:
        """The side's observation as a graph, for graph networks; None: the game's
        observations aren't graphs, and its players get flat networks."""
        ...

    def defaultRewards(self) -> RewardSettings:
        """The game's reward settings, as they are when a run sets none."""
        ...

    def rewardOptions(self) -> RewardOptions:
        """The reward keys a run config may set: the whole game's, and each side's
        (named without the side), as options whose None is a key left out."""
        ...

    def rewardsFor(self, side: Side, settings: Mapping[str, Any]) -> RewardSettings:
        """The reward settings of a run that trains `side`: the defaults, with
        `settings` (the keys of `rewardOptions` given, by field name: the
        game's own and the side's) in their place; ValueError for a key the
        game or the side doesn't have, or a value it refuses (a shaper the side
        has none of)."""
        ...

    def actionKind(self, env: TurnBasedEnv, side: Side, action: int) -> str:
        """What kind of decision `action` is for the side, in the game's words, for
        reports of how a player plays (Whitechapel's police: move, search, arrest)."""
        ...

    def env(self, episode: str, reads: frozenset[str], rewards: RewardSettings | None = None) -> TurnBasedEnv:
        """A new environment whose episodes are `episode`, running what `reads`
        names (and no more: an optional part costs time), with `rewards`
        (None: `defaultRewards`). Once an episode is over, each side's info holds
        its EpisodeEnd (core/observation_keys.py EPISODE_END)."""
        ...
