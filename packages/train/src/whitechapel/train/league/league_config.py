from dataclasses import dataclass, field
from pathlib import Path

from whitechapel.core.option import option
from whitechapel.core.side import Side
from whitechapel.train import paths
from whitechapel.train.league.league_side import LeagueSide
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
    envs: int = option(default=TrainConfig.envs, helpText="worker processes per training run")
    parallelRuns: int = option(default=2, helpText="training runs at a time (the two mains, then the exploiters)")
    trainEval: int = option(default=100, helpText="games per evaluation inside a training run")
    trainEvalWorkers: int | None = option(
        default=TrainConfig.evalWorkers,
        helpText="worker processes per evaluation inside a training run (left out: envs)",
    )
    evalGames: int = option(default=20, helpText="games per evaluation match (the meta-game table)")
    supportGames: int = option(
        default=60,
        helpText="games a pair plays in all once both players are in the Nash mix (the mix is solved on those pairs)",
    )
    poolGames: int = option(
        default=100,
        helpText="games a main plays in all against each player of its fixed pool (the other side's pool), "
        "and the side's benchmark against each player of the other side",
    )
    maxNetworks: int = option(
        default=20,
        helpText="networks kept per side (the pool, the latest main and each exploiter's latest snapshot "
        "are never pruned)",
    )
    pruneAfter: int = option(
        default=3,
        helpText="only a network outside the Nash mix now and at the start of this many generations is pruned",
    )
    seed: int = option(default=0, helpText="base seed")
    # each side's table, by side value (train/league/league_side.py): its pool, budgets, base network,
    # rewards, PPO and warm-up settings
    sides: dict[str, LeagueSide] = field(default_factory=dict)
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
    # the league's own matches; its training runs trace their evaluations by TrainConfig's default
    telemetry: bool = option(
        default=TrainConfig.telemetry,
        helpText="trace the league's games, its runs' evaluations and its matches (doc/telemetry.md)",
    )

    def side(self, side: Side) -> LeagueSide:
        """The side's table (none given: the defaults)."""
        return self.sides.get(side.value, LeagueSide())

    @property
    def pools(self) -> dict[str, tuple[str, ...]]:
        """Each side's pool, by side value: what the other side's warm-up plays."""
        return {value: table.roles.pool for value, table in self.sides.items()}

    @property
    def folder(self) -> Path:
        """Where everything the league uses and makes lives: its registry,
        base/, imports/, runs/, traces/, report/ and deploy/ (so a league is one folder)."""
        return self.location if self.location is not None else paths.LEAGUES / self.name

    def basePath(self, side: Side) -> Path:
        """The league's own copy of the side's base network (base/<side>.pt)."""
        return self.folder / "base" / f"{side.value}.pt"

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
    def tracesFolder(self) -> Path:
        """Its matches' traces, one per generation (matches-<generation>; the bootstrap's matches-0)."""
        return self.folder / "traces"

    @property
    def deployFolder(self) -> Path:
        """Its deployment pick: <side>.pt for each side and pick.txt."""
        return self.folder / "deploy"

    def base(self, side: Side) -> str:
        """Where the side's base network comes from (the warm-up's, or its
        table's `base`); the league copies it to `basePath` the first time."""
        base = self.side(side).base
        if base is None:
            raise ValueError(
                f"the league starts from the warm-up's networks: no {side.value} base network "
                f"(--curriculum NAME, or --{side.value}-base)"
            )
        return base
