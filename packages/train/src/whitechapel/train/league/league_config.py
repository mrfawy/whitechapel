from dataclasses import dataclass, field
from pathlib import Path

from whitechapel.core.option import option
from whitechapel.core.population import Population
from whitechapel.train import paths
from whitechapel.train.league.league_population import LeaguePopulation
from whitechapel.train.population_roles import PopulationRoles
from whitechapel.train.train_config import TrainConfig


@dataclass
class LeagueConfig:
    """How a league runs (doc/rl-review.md R6.3). Its data lives in `folder`.
    The fields made with `option` are the command line's options; the shares
    and thresholds are AlphaStar's, measured against the Nash mix where the
    game is lopsided."""

    name: str = option(
        default="default", helpText="league name: its data is in training/leagues/<name>/ (unless `location`)"
    )
    location: Path | None = None
    # a league run keeps its last network whatever its evaluations say, so they only measure it:
    # by default once at the start and once at the end, on enough games to tell them apart
    epoch: int = option(
        default=0, helpText="decisions between a training run's own evaluations (0: only at its start and end)"
    )
    envs: int = option(default=TrainConfig.envs, helpText="worker processes per training run")
    parallelRuns: int = option(default=2, helpText="training runs at a time (the two mains, then the exploiters)")
    trainEval: int = option(default=100, helpText="games per evaluation inside a training run")
    evalGames: int = option(default=20, helpText="games per evaluation match (the meta-game table)")
    supportGames: int = option(
        default=60,
        helpText="games a pair plays in all once both players are in the Nash mix (the mix is solved on those pairs)",
    )
    poolGames: int = option(
        default=100,
        helpText="games a main plays in all against each player of its fixed pool (its opponents' pool), "
        "and its population's benchmark against each of its opponents",
    )
    maxNetworks: int = option(
        default=20,
        helpText="networks kept per population (the pool, the latest main and each exploiter's latest snapshot "
        "are never pruned)",
    )
    pruneAfter: int = option(
        default=3,
        helpText="only a network outside the Nash mix now and at the start of this many generations is pruned",
    )
    seed: int = option(default=0, helpText="base seed")
    # each population's table, by name: its roles, budgets, base network and PPO settings, a LeaguePopulation
    populations: dict[str, LeaguePopulation] = field(default_factory=dict)
    # a main's opponents: shares of games (a group with nobody in it gives its share to the others)
    selfPlayShare: float = option(default=0.35, helpText="share of a main's games against its opponents' current main")
    nashShare: float = option(
        default=0.5, helpText="... against its opponents' Nash mix at the start of the generation"
    )
    verificationShare: float = option(
        default=0.15,
        helpText="... against its opponents' past mains and main exploiters it does worse against than the mix",
    )
    mainExploiters: bool = option(default=True, helpText="train a main exploiter per population every generation")
    leagueExploiters: bool = option(default=True, helpText="train a league exploiter per population every generation")
    exploitGap: float = option(
        default=0.4,
        helpText="a main exploiter has exploited the main once it closes this share of the gap above its "
        "population's mix",
    )
    struggleShare: float = option(
        default=0.4, helpText="a main exploiter struggles below this share of its population's mix's win rate"
    )
    curriculumShare: float = option(
        default=0.5, helpText="share of a struggling main exploiter's games against past mains"
    )
    exploiterTimeout: int = option(default=2, helpText="runs after which a main exploiter joins and resets anyway")
    leagueResetChance: float = option(
        default=0.25, helpText="chance a league exploiter resets to the base network after it joins"
    )
    progressPlots: bool = option(
        default=True, helpText="draw the progress plots every generation: in TensorBoard, and the report in report/"
    )

    def of(self, population: Population) -> LeaguePopulation:
        """The population's table (none given: the defaults)."""
        return self.populations.get(population.name, LeaguePopulation())

    @property
    def roles(self) -> dict[str, PopulationRoles]:
        """Each population's roles, by name: what the warm-up copies and plays."""
        return {name: table.roles for name, table in self.populations.items()}

    @property
    def folder(self) -> Path:
        """Where everything the league uses and makes lives: its registry,
        base/, imports/, runs/, report/ and deploy/ (so a league is one folder)."""
        return self.location if self.location is not None else paths.LEAGUES / self.name

    def basePath(self, population: Population) -> Path:
        """The league's own copy of the population's base network (base/<population>.pt)."""
        return self.folder / "base" / f"{population.name}.pt"

    @property
    def importsFolder(self) -> Path:
        """The league's own copies of the checkpoints in the populations' pools."""
        return self.folder / "imports"

    @property
    def runsFolder(self) -> Path:
        """Its training runs' checkpoints, one folder per run."""
        return self.folder / "runs"

    @property
    def reportFolder(self) -> Path:
        """Its report, rewritten every generation: the progress plots, summary.txt."""
        return self.folder / "report"

    @property
    def deployFolder(self) -> Path:
        """Its deployment pick: <population>.pt for each population and pick.txt."""
        return self.folder / "deploy"

    def base(self, population: Population) -> str:
        """Where the population's base network comes from (the warm-up's, or its
        table's `base`); the league copies it to `basePath` the first time."""
        base = self.of(population).base
        if base is None:
            raise ValueError(
                f"the league starts from the warm-up's networks: no {population.name} base network "
                f"(--curriculum NAME, or base in the [{population.name}] table)"
            )
        return base
