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
from thoth.train.benchmark.active_pool import ActivePool
from thoth.train.benchmark.benchmark import Benchmark
from thoth.train.benchmark.benchmark_score import BenchmarkScore
from thoth.train.evaluation_matches import EvaluationMatches
from thoth.train.matches import matches
from thoth.train.matches.match_player import MatchPlayer
from thoth.train.train_config import TrainConfig


@dataclass(frozen=True)
class BenchmarkRuler:
    """Agents measured on a game's benchmark, against its active pool: an
    agent (a checkpoint, or a bot by name) plays its side against its
    population's pool (from both seats in a symmetric game), as a run's
    evaluation plays its eval opponents (EvaluationMatches, on the
    benchmark's seed or its fresh one), in `workers` processes. No verdicts:
    the score, per member and in its means with their noise, is what
    decisions are made from.

    A score is measured once per pool, and kept beside its agent
    (<agent>.benchmark-<game>-<fingerprint>.json, the fingerprint of the exact
    pool, fresh or not); a bot's, which has no file, in
    training/benchmarks/<game>/. A pool a promotion changed is another
    fingerprint: the score is measured again when it is next asked for."""

    game: Game
    pool: ActivePool
    workers: int = TrainConfig.envs
    playMatches: MatchPlayer = matches.playJobs

    @classmethod
    def forGame(cls, game: Game, workers: int) -> "BenchmarkRuler":
        """The ruler of the game's benchmark config and its log as it is now."""
        return cls(game, ActivePool.of(Benchmark.load(game)), workers)

    @property
    def benchmark(self) -> Benchmark:
        return self.pool.benchmark

    def score(self, agent: str, side: Side, *, fresh: bool = False) -> BenchmarkScore:
        """The agent's score as `side`: kept from before, or measured now and kept."""
        cached = self.cached(agent, side, fresh=fresh)
        if cached is not None:
            return cached
        score = self.measured(agent, side, fresh=fresh)
        score.save(self.scoreFile(agent, side, fresh=fresh))
        return score

    def cached(self, agent: str, side: Side, *, fresh: bool = False) -> BenchmarkScore | None:
        """The agent's score as `side` if it has been measured on this pool; None if not."""
        path = self.scoreFile(agent, side, fresh=fresh)
        return BenchmarkScore.load(path) if path.exists() else None

    def scoreFile(self, agent: str, side: Side, *, fresh: bool) -> Path:
        """Where the agent's score on this pool is kept."""
        name = f"benchmark-{self.game.name}-{self.pool.fingerprint(self.game, side, fresh=fresh)}.json"
        if isCheckpoint(agent):
            path = Path(agent)
            return path.with_name(f"{path.stem}.{name}")
        return paths.BENCHMARK_RECORDS / self.game.name / f"{side.value}-{agent}.{name}"

    def measured(self, agent: str, side: Side, *, fresh: bool = False) -> BenchmarkScore:
        """The agent's games as `side` against its population's pool, played now."""
        if isCheckpoint(agent):
            self._checkSide(agent, side)
        config = self.evaluation(side, fresh=fresh)
        evaluation = EvaluationMatches(self.game, config, self.benchmark.episodeOf(self.game), self.playMatches)
        played = evaluation.played(agent, traced=False)
        members = {
            opponent.label: tally.record(WIN, side)
            for opponent, tally in zip(config.evaluated, played.tallies, strict=True)
        }
        anchors = tuple(member.label for member in self.benchmark.anchorsOf(self.game, side))
        return BenchmarkScore(
            specName(agent),
            side.value,
            self.pool.fingerprint(self.game, side, fresh=fresh),
            self.pool.logRecord,
            fresh,
            members,
            anchors,
            self._trainedAgainst(agent, config),
        )

    def evaluation(self, side: Side, *, fresh: bool) -> TrainConfig:
        """The evaluation an agent of `side` plays on the pool, as a run's
        evaluations are played (train/evaluation_matches.py): its members'
        games, on the benchmark's seed or the fresh one, untraced."""
        pool = self.pool.members(self.game, side)
        return TrainConfig(
            side=side,
            trainingOpponents=pool,
            evalOpponents=pool,
            evalGames=self.benchmark.games * len(pool),
            seed=self.pool.seed(fresh=fresh),
            envs=self.workers,
            telemetry=False,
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
        trained = {specName(opponent["spec"]) for opponent in record.get("trainingOpponents", [])}
        return tuple(member.label for member in config.evaluated if specName(member.spec) in trained)


def specName(spec: str) -> str:
    """A spec as two of them compare, and as the log keeps it: a checkpoint by its path from the root."""
    return portable(spec) if isCheckpoint(spec) else spec
