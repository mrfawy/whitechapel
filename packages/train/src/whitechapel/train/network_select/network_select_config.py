from dataclasses import dataclass, field

from whitechapel.core.option import option
from whitechapel.core.population import Population
from whitechapel.train.network_select.candidate import Candidate
from whitechapel.train.population_roles import PopulationRoles
from whitechapel.train.ppo_config import PPOConfig

MATRIX_SEED = 90_000_000  # the payoff matrix's games: the same for every pairing in every round


@dataclass(frozen=True)
class NetworkSelectConfig:
    """One network selection (train/network_select/): the game's populations
    (core/population.py), their candidates and the protocol they share.

    roles: each population's teacher and pool, by population name
    (train/population_roles.py): a population's candidates copy its teacher in
    the warm-up, from the teacher's games against its opponents' pool, as in a
    league's warm-up. ppo: each population's PPO settings, by population name
    (PPO's defaults for one left out). seed: the master seed every other seed
    comes from. games: per pair of the payoff matrix. budget: the decisions
    every candidate still in trains each round, so that all have the same
    experience whenever they are compared. epsilon: the share of each
    population's opponent mix spread evenly over its candidates, so that the
    others keep meeting the weaker ones. A candidate clearly behind its
    population's best for `dropAfter` rounds in a row is dropped, while more
    than `finalists` are left. The rounds stop after `maxRounds`, or once each
    population's Nash mix has moved less than `stableBelow` (total variation)
    for `stableRounds` rounds in a row. envs: worker processes per training
    run; parallel: runs at a time (the matches use envs x parallel)."""

    name: str
    populations: tuple[Population, ...]  # the game's (populationsOf), in its order
    candidates: tuple[Candidate, ...]
    roles: dict[str, PopulationRoles] = field(default_factory=dict)
    ppo: dict[str, PPOConfig] = field(default_factory=dict)  # each population's runs' settings, by population name
    seed: int = option(default=0, helpText="the master seed, which every other seed comes from")
    games: int = option(default=40, helpText="games per pair of the payoff matrix")
    budget: int = option(default=50_000, helpText="decisions every candidate trains each round")
    epsilon: float = option(default=0.2, helpText="share of an opponent mix spread evenly")
    finalists: int = option(default=3, helpText="the fewest candidates a population drops to")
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
        """Candidates for every population, each of a population of the game, each id once."""
        for players in self.populations:
            if not self.of(players):
                raise ValueError(f"a network selection needs {players.name} candidates")
        names = {players.name for players in self.populations}
        strangers = [candidate.id for candidate in self.candidates if candidate.population not in names]
        if strangers:
            raise ValueError(f"these candidates play for no population of the game: {', '.join(strangers)}")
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

    def ppoOf(self, players: Population) -> PPOConfig:
        return self.ppo.get(players.name, PPOConfig())

    def of(self, players: Population) -> tuple[Candidate, ...]:
        """The population's candidates, in their order."""
        return tuple(candidate for candidate in self.candidates if candidate.population == players.name)

    @property
    def matrixSeed(self) -> int:
        return MATRIX_SEED + 100_000 * self.seed

    def trainSeed(self, number: int, candidate: Candidate) -> int:
        """The seed of round `number`'s training run of `candidate`."""
        return 1_000_000 * self.seed + 1_000 * number + self.candidates.index(candidate)
