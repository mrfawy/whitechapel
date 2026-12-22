from dataclasses import dataclass
from pathlib import Path

from whitechapel.core.option import option
from whitechapel.research.contracts.unit_kind import UnitKind

RESEARCH = Path("training") / "research"  # every study's folder, under the working directory
LEAGUE = "packages/train/src/whitechapel/train/league/"
# the evaluation: the league's verdict per generation (pool_judge.py, its games and its records), the
# fixed pool's strength, and the engine every evaluation game is played by (train/matches/)
EVALUATION = (
    f"{LEAGUE}progress.py",
    f"{LEAGUE}match_totals.py",
    f"{LEAGUE}pool_judge.py",
    f"{LEAGUE}pool_games.py",
    f"{LEAGUE}pool_verdict_records.py",
    f"{LEAGUE}models/pool_verdict.py",
    "packages/train/src/whitechapel/train/matches/",
)


@dataclass(frozen=True)
class ResearchConfig:
    """A study (doc/universal-trainer.md): the league it starts, how the
    orchestrator waits and how long each step may take, the harness no change
    may touch, the gate's checks, and where the agents and the trainer work.
    Every field is an option of `python -m whitechapel.research` and a key of
    packages/research/config/research.toml."""

    study: str = option(default="study", helpText="the study's name: its folder is training/research/<study>/")
    league: str = option(default="fast5", helpText="the league the study starts")
    leagueConfig: str = option(
        default="packages/train/config/league.toml", helpText="the league's config, which the trainer runs"
    )
    curriculum: str | None = option(default=None, helpText="its warm-up (training/curricula/<name>/), if it has one")
    warmUpRounds: int = option(default=4, helpText="the most warm-up rounds the safe default runs")
    pollMinutes: float = option(default=5.0, helpText="minutes between looks at a running unit")
    decideMinutes: float = option(default=60.0, helpText="how long the crew may take to decide")
    diagnoseMinutes: float = option(default=60.0, helpText="how long the diagnosis may take")
    harness: tuple[str, ...] = option(
        default=(
            "packages/core/",
            "packages/research/",
            *EVALUATION,
            "Makefile",
        ),
        helpText="paths no change may touch: the evaluation and the research system, and the game's rules "
        "(the study's config adds the game's own paths)",
    )
    fixedKeys: tuple[str, ...] = option(
        default=("pool", "benchmark", "pool-batch", "pool-margin", "pool-cap"),
        helpText="keys of the league config no change may touch: the fixed opponents, the benchmarks and how "
        "each generation is judged",
    )
    shapingPaths: tuple[str, ...] = option(
        default=(), helpText="where the game's rewards are (its config's): a change there needs a test of its own"
    )
    shapingTests: str = option(default="", helpText="where those tests are")
    gateCommands: tuple[str, ...] = option(
        default=("make lint", "make test-fast"), helpText="commands a change must pass, each run from its checkout"
    )
    gateMinutes: float = option(default=90.0, helpText="how long the gate's commands may take")
    agentCommand: str = option(default="claude", helpText="the agents' command line (a model with tool use)")
    diagnosisWorkers: int = option(default=4, helpText="worker processes for the runs' diagnoses")
    evaluationWorkers: int = option(default=4, helpText="worker processes for a change's verdict games")

    @property
    def folder(self) -> Path:
        return RESEARCH / self.study

    @property
    def storePath(self) -> Path:
        return self.folder / "study.sqlite"

    @property
    def crewCheckout(self) -> Path:
        """The crew's working copy of the research branch: it edits and commits there."""
        return self.folder / "crew"

    @property
    def trainerCheckout(self) -> Path:
        """The working copy the trainer runs from, at the commit of the running unit."""
        return self.folder / "trainer"

    @property
    def branch(self) -> str:
        return f"research/{self.study}"

    @property
    def firstKind(self) -> UnitKind:
        """A study with a warm-up starts with its first round, one without with a generation."""
        return UnitKind.warmupRound if self.curriculum else UnitKind.generation
