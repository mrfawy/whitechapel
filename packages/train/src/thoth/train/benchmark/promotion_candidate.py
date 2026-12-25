from dataclasses import dataclass

from thoth.train.benchmark.benchmark_score import BenchmarkScore, percent


@dataclass(frozen=True)
class PromotionCandidate:
    """A kept agent a promotion would add to a pool: its score on the
    benchmark's games and on fresh ones, against the same members."""

    score: BenchmarkScore
    fresh: BenchmarkScore

    def line(self) -> str:
        return f"{self.score.agent}: {self.score.line()}; on fresh seeds {percent(self.fresh.estimate())}"
