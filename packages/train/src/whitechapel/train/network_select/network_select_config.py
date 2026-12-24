from dataclasses import dataclass, field

from whitechapel.core.option import option
from whitechapel.core.reward_settings import RewardSettings
from whitechapel.core.side import Side
from whitechapel.train.imitate_config import ImitateConfig
from whitechapel.train.network_select.candidate import Candidate
from whitechapel.train.ppo_config import PPOConfig
from whitechapel.train.side_roles import SideRoles

MATRIX_SEED = 90_000_000  # the payoff matrix's games: the same for every pairing in every round


@dataclass(frozen=True)
class NetworkSelectConfig:
    """One network selection (train/network_select/): the game's sides, its
    candidates and the protocol they share.

    roles: each side's pool, and imitate: what each side's candidates copy
    in the warm-up (its teacher and the most rounds), by side value: a side's
    candidates copy its teacher from the teacher's games against the other
    side's pool, as in a league's warm-up. rewards and ppo: each side's runs'
    rewards and PPO settings, by side value (the game's and PPO's defaults for
    a side left out). seed: the master seed every other seed comes from.
    games: per pairing of the payoff matrix. budget: the decisions every
    candidate still in trains each round, so that all have the same
    experience whenever they are compared. epsilon: the share of each side's
    opponent mix spread evenly over its candidates, so that the others keep
    meeting the weaker ones. A candidate clearly behind its side's best for
    `dropAfter` rounds in a row is dropped, while more than `finalists` are
    left. The rounds stop after `maxRounds`, or once each side's Nash mix has
    moved less than `stableBelow` (total variation) for `stableRounds` rounds in
    a row. envs: worker processes per training run; parallel: runs at a time
    (the matches use envs x parallel)."""

    name: str
    sides: tuple[Side, Side]  # the game's, in its order
    candidates: tuple[Candidate, ...]
    roles: dict[str, SideRoles] = field(default_factory=dict)
    imitate: dict[str, ImitateConfig] = field(default_factory=dict)  # each side's warm-up, by side value
    rewards: dict[str, RewardSettings] = field(default_factory=dict)  # each side's runs' rewards, by side value
    ppo: dict[str, PPOConfig] = field(default_factory=dict)  # each side's runs' settings, by side value
    seed: int = option(default=0, helpText="the master seed, which every other seed comes from")
    games: int = option(default=40, helpText="games per pairing of the payoff matrix")
    budget: int = option(default=50_000, helpText="decisions every candidate trains each round")
    epsilon: float = option(default=0.2, helpText="share of an opponent mix spread evenly")
    finalists: int = option(default=3, helpText="the fewest candidates a side drops to")
    dropAfter: int = option(default=2, helpText="rounds in a row clearly behind before a drop")
    maxRounds: int = option(default=10, helpText="the most rounds after the warm-up")
    stableBelow: float = option(default=0.1, helpText="stop once the Nash mixes move less than this ...")
    stableRounds: int = option(default=2, helpText="... for this many rounds in a row")
    envs: int = option(default=3, helpText="worker processes per training run")
    parallel: int = option(default=2, helpText="training runs at a time")

    def __post_init__(self):
        self._checkCandidates()
        self._checkSettings()

    def _checkCandidates(self) -> None:
        """Candidates on both sides, each of a side of the game, each id once."""
        for side in self.sides:
            if not self.of(side):
                raise ValueError(f"a network selection needs {side.value} candidates")
        strangers = [candidate.id for candidate in self.candidates if candidate.side not in self.sides]
        if strangers:
            raise ValueError(f"these candidates play no side of the game: {', '.join(strangers)}")
        ids = [candidate.id for candidate in self.candidates]
        if len(set(ids)) != len(ids):
            raise ValueError(f"a candidate id is used twice: {', '.join(ids)}")

    def _checkSettings(self) -> None:
        """A share for epsilon, counts of at least 1, and no negative round settings."""
        if not 0.0 <= self.epsilon <= 1.0:
            raise ValueError(f"epsilon is a share, from 0 to 1, not {self.epsilon}")
        counts = (self.games, self.budget, self.finalists, self.dropAfter, self.stableRounds, self.envs, self.parallel)
        if min(counts) < 1:
            raise ValueError("games, budget, finalists, drop-after, stable rounds, envs and parallel are at least 1")
        if self.maxRounds < 0 or self.stableBelow < 0:
            raise ValueError("max rounds and stable-below are at least 0")

    def ppoOf(self, side: Side) -> PPOConfig:
        return self.ppo.get(side.value, PPOConfig())

    def imitateOf(self, side: Side) -> ImitateConfig:
        return self.imitate.get(side.value, ImitateConfig())

    def rewardsOf(self, side: Side) -> RewardSettings | None:
        """The side's runs' rewards; None: the game's."""
        return self.rewards.get(side.value)

    @property
    def pools(self) -> dict[str, tuple[str, ...]]:
        """Each side's pool, by side value: what the other side's warm-up plays."""
        return {value: roles.pool for value, roles in self.roles.items()}

    def of(self, side: Side) -> tuple[Candidate, ...]:
        """The side's candidates, in their order."""
        return tuple(candidate for candidate in self.candidates if candidate.side == side)

    @property
    def matrixSeed(self) -> int:
        return MATRIX_SEED + 100_000 * self.seed

    def trainSeed(self, number: int, candidate: Candidate) -> int:
        """The seed of round `number`'s training run of `candidate`."""
        return 1_000_000 * self.seed + 1_000 * number + self.candidates.index(candidate)
