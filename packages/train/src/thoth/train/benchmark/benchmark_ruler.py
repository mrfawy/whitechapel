from dataclasses import dataclass
from pathlib import Path

from thoth.agents.checkpoint import Checkpoint
from thoth.agents.paths import checkpointPath, portable
from thoth.agents.spec import isCheckpoint
from thoth.core.game import Game
from thoth.core.metrics import WIN
from thoth.core.seats import playsAs
from thoth.core.side import Side
from thoth.train import paths
from thoth.train.benchmark.benchmark import Benchmark
from thoth.train.benchmark.benchmark_score import BenchmarkScore
from thoth.train.evaluation_matches import EvaluationMatches
from thoth.train.matches import matches
from thoth.train.matches.match_player import MatchPlayer
from thoth.train.train_config import TrainConfig

FRESH = "-fresh"  # a score on fresh seeds, in its file's name


@dataclass(frozen=True)
class BenchmarkRuler:
    """Agents measured on a game's benchmark version: an agent (a checkpoint,
    or a bot by name) plays its side against its population's pool (from both
    seats in a symmetric game), as a run's evaluation plays its eval opponents
    (EvaluationMatches, on the benchmark's seed or its fresh one), in
    `workers` processes. No verdicts: the score, per member and in total
    with its noise, is what decisions are made from.

    A score is measured once per version, and fresh or not, and kept beside
    its agent (<agent>.benchmark-<game>-v<n>.json, -fresh before .json on
    fresh seeds); a bot's, which has no file, in training/benchmarks/<game>/."""

    game: Game
    benchmark: Benchmark
    workers: int = TrainConfig.envs
    playMatches: MatchPlayer = matches.playJobs

    def score(self, agent: str, side: Side, *, fresh: bool = False) -> BenchmarkScore:
        """The agent's score as `side`: kept from before, or measured now and kept."""
        cached = self.cached(agent, side, fresh=fresh)
        if cached is not None:
            return cached
        score = self.measured(agent, side, fresh=fresh)
        score.save(self.scoreFile(agent, side, fresh=fresh))
        return score

    def cached(self, agent: str, side: Side, *, fresh: bool = False) -> BenchmarkScore | None:
        """The agent's score as `side` if it has been measured on this version; None if not."""
        path = self.scoreFile(agent, side, fresh=fresh)
        return BenchmarkScore.load(path) if path.exists() else None

    def scoreFile(self, agent: str, side: Side, *, fresh: bool) -> Path:
        """Where the agent's score on this version is kept."""
        name = f"benchmark-{self.game.name}-v{self.benchmark.version}{FRESH if fresh else ''}.json"
        if isCheckpoint(agent):
            path = Path(agent)
            return path.with_name(f"{path.stem}.{name}")
        return paths.BOT_SCORES / self.game.name / f"{side.value}-{agent}.{name}"

    def measured(self, agent: str, side: Side, *, fresh: bool = False) -> BenchmarkScore:
        """The agent's games as `side` against its population's pool, played now."""
        if isCheckpoint(agent):
            self._checkSide(agent, side)
        config = self.benchmark.evaluation(self.game, side, fresh=fresh, workers=self.workers)
        evaluation = EvaluationMatches(self.game, config, self.benchmark.episodeOf(self.game), self.playMatches)
        played = evaluation.played(agent, traced=False)
        members = {
            opponent.label: tally.record(WIN, side)
            for opponent, tally in zip(config.evaluated, played.tallies, strict=True)
        }
        name = portable(agent) if isCheckpoint(agent) else agent
        return BenchmarkScore(
            name, side.value, self.benchmark.version, fresh, members, self._trainedAgainst(agent, config)
        )

    def _checkSide(self, agent: str, side: Side) -> None:
        trained = Checkpoint.load(checkpointPath(agent)).side
        if not playsAs(self.game, trained, side):
            raise ValueError(f"{agent} plays {trained}, not {side.value}")

    @staticmethod
    def _trainedAgainst(agent: str, config: TrainConfig) -> tuple[str, ...]:
        """The pool's members the agent trained against, by label (from its
        checkpoint's record; a bot: none)."""
        if not isCheckpoint(agent):
            return ()
        record = Checkpoint.load(checkpointPath(agent)).meta.get("config", {})
        trained = {_named(opponent["spec"]) for opponent in record.get("trainingOpponents", [])}
        return tuple(member.label for member in config.evaluated if _named(member.spec) in trained)


def _named(spec: str) -> str:
    """A spec as two of them compare: a checkpoint by its path from the root."""
    return portable(spec) if isCheckpoint(spec) else spec
