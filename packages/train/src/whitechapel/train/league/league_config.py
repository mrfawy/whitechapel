from dataclasses import dataclass, field
from pathlib import Path

from whitechapel.core.option import option
from whitechapel.core.side import Side
from whitechapel.train import paths
from whitechapel.train.ppo_config import PPOConfig
from whitechapel.train.side_roles import SideRoles
from whitechapel.train.train_config import TrainConfig

MAIN_BUDGET = 150_000  # decisions per main's run: the main is what gets deployed, so it gets most of the training
EXPLOITER_BUDGET = 50_000  # decisions per exploiter's run


@dataclass
class LeagueConfig:
    """How a league runs (doc/rl-review.md R6.3). Its data lives in `folder`.
    The fields made with `option` are the command line's options; the shares
    and thresholds are AlphaStar's, measured against the Nash mix where the
    game is lopsided."""

    name: str = "default"  # its data: training/leagues/<name>/ unless `location` says otherwise
    location: Path | None = None
    # a league run keeps its last network whatever its evaluations say, so they only measure it:
    # by default once at the start and once at the end, on enough games to tell them apart
    epoch: int = option(
        default=0, helpText="decisions between a training run's own evaluations (0: only at its start and end)"
    )
    envs: int = option(default=TrainConfig.envs, helpText="worker processes per training run")
    parallelRuns: int = option(default=2, helpText="training runs at a time (the two mains, then the exploiters)")
    trainEval: int = option(default=100, helpText="games per evaluation inside a training run")
    learningRate: float = option(default=PPOConfig.learningRate, helpText="PPO's step size in every training run")
    evalGames: int = option(default=20, helpText="games per evaluation match (the meta-game table)")
    supportGames: int = option(
        default=60,
        helpText="games a pair plays in all once both players are in the Nash mix (the mix is solved on those pairs)",
    )
    poolGames: int = option(
        default=100,
        helpText="games a main plays in all against each player of its fixed pool (the other side's pool), and the side's "
        "benchmark against each player of the other side",
    )
    maxNetworks: int = option(
        default=20,
        helpText="networks kept per side (the pool, the latest main and each exploiter's latest snapshot are never pruned)",
    )
    pruneAfter: int = option(
        default=3,
        helpText="only a network outside the Nash mix now and at the start of this many generations is pruned",
    )
    seed: int = option(default=0, helpText="base seed")
    # decisions per training run, by side value: a main's and an exploiter's (the command line's
    # --<side>-main-budget and --<side>-exploiter-budget, a pair per side of the game). 0 trains
    # nothing: the side's runs, evaluations and snapshots go on, its weights never change
    mainBudgets: dict[str, int] = field(default_factory=dict)
    exploiterBudgets: dict[str, int] = field(default_factory=dict)
    # each side's teacher, pool and benchmark, by side value (train/side_roles.py; the command
    # line's --<side>-teacher, --<side>-pool and --<side>-benchmark, the [<side>] table of the file)
    roles: dict[str, SideRoles] = field(default_factory=dict)
    # every learner starts from its side's base network and every reset returns to it: the
    # warm-up's, by side value (the command line's --base-<side>, one option per side of the game)
    bases: dict[str, str] = field(default_factory=dict)
    # a main's opponents: shares of games (a group with nobody in it gives its share to the others)
    selfPlayShare: float = option(
        default=0.35, helpText="share of a main's games against the other side's current main"
    )
    nashShare: float = option(
        default=0.5, helpText="... against the other side's Nash mix at the start of the generation"
    )
    verificationShare: float = option(
        default=0.15,
        helpText="... against the other side's past mains and main exploiters it does worse against than the mix",
    )
    mainExploiters: bool = option(default=True, helpText="train a main exploiter per side every generation")
    leagueExploiters: bool = option(default=True, helpText="train a league exploiter per side every generation")
    exploitGap: float = option(
        default=0.4,
        helpText="a main exploiter has exploited the main once it closes this share of the gap above its side's mix",
    )
    struggleShare: float = option(
        default=0.4, helpText="a main exploiter struggles below this share of its side's mix's win rate"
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

    def __post_init__(self):
        kinds = (("main", self.mainBudgets), ("exploiter", self.exploiterBudgets))
        negative = {f"{side} {kind}": b for kind, budgets in kinds for side, b in budgets.items() if b < 0}
        if negative:
            raise ValueError(f"a budget is a number of decisions, 0 or more: {negative}")

    def mainBudget(self, side: Side) -> int:
        """Decisions per main's training run of the side (each generation)."""
        return self.mainBudgets.get(side.value, MAIN_BUDGET)

    def exploiterBudget(self, side: Side) -> int:
        """Decisions per exploiter's training run of the side (each role, each generation)."""
        return self.exploiterBudgets.get(side.value, EXPLOITER_BUDGET)

    @property
    def folder(self) -> Path:
        """Where everything the league uses and makes lives: its registry,
        base/, imports/, runs/, report/ and deploy/ (so a league is one folder)."""
        return self.location if self.location is not None else paths.LEAGUES / self.name

    def basePath(self, side: Side) -> Path:
        """The league's own copy of the side's base network (base/<side>.pt)."""
        return self.folder / "base" / f"{side.value}.pt"

    def role(self, side: Side) -> SideRoles:
        """The side's teacher, pool and benchmark (none set: none)."""
        return self.roles.get(side.value, SideRoles())

    @property
    def importsFolder(self) -> Path:
        """The league's own copies of the checkpoints in the sides' pools."""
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
        """Its deployment pick: <side>.pt for each side and pick.txt."""
        return self.folder / "deploy"

    def base(self, side: Side) -> str:
        """Where the side's base network comes from (the warm-up's, given on the
        command line); the league copies it to `basePath` the first time."""
        base = self.bases.get(side.value)
        if base is None:
            raise ValueError(
                f"the league starts from the warm-up's networks: no {side.value} base network "
                f"(--curriculum NAME, or --base-{side.value})"
            )
        return base
