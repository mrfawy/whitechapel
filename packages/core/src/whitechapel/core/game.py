from typing import Protocol

from whitechapel.core.graph_spec import GraphSpec
from whitechapel.core.reward_settings import RewardSettings
from whitechapel.core.side import Side
from whitechapel.core.turn_based_env import TurnBasedEnv
from whitechapel.core.warm_up import WarmUp


class Game(Protocol):
    """A two-sided, turn-based game as the trainer sees it: its sides, its
    environment (PettingZoo AEC), and how an episode ended. The trainer (train/)
    knows games only through this, so it trains any game that implements it;
    Whitechapel's is env/rl/whitechapel_game.py. Its scripted policies register
    themselves by name (core/policy_registry.py) when its package is imported.

    A game object is plain and picklable: the trainer sends it to worker processes."""

    @property
    def name(self) -> str: ...

    @property
    def sides(self) -> tuple[Side, Side]:
        """Both sides, the seats at the table as the rules know them; the first
        is the rows of the league's tables."""
        ...

    @property
    def symmetric(self) -> bool:
        """Whether both seats play by the same rules (chess), so one population
        of players plays either seat (core/population.py); both seats then have
        the same observation and action spaces, graph and reads."""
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
        """How the side's warm-up records its teacher: the game knows how many of
        its decisions make a recording, and how alike they are (the teacher
        itself, and whom it plays, are the config's)."""
        ...

    def observationReads(self, side: Side) -> frozenset[str]:
        """What a policy playing from the side's observation reads (`Policy.reads`)."""
        ...

    def graph(self, side: Side) -> GraphSpec | None:
        """The side's observation as a graph, for graph networks; None: the game's
        observations aren't graphs, and its players get flat networks."""
        ...

    def defaultRewards(self) -> RewardSettings:
        """The game's reward settings: a dataclass whose tunable weights are
        options (core/option.py), which a training command offers and fills in."""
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
