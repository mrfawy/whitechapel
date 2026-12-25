from dataclasses import dataclass

from thoth.train.benchmark.benchmark_score import BenchmarkScore, percent
from thoth.train.benchmark.promotion_candidate import PromotionCandidate


@dataclass(frozen=True)
class PoolProposal:
    """What a promotion would do to one population's pool (PromotionRules):
    due when the population's kept best scores above `threshold` (the pool no
    longer tells its agents apart); then the kept agents of the population it
    plays against that are at least as strong as the pool's strongest member,
    measured as an agent of that population (`strongest`), and the members
    every agent of this population measured on the version beats."""

    side: str
    threshold: float
    keptBest: BenchmarkScore | None = None
    keptBestFresh: BenchmarkScore | None = None
    strongest: BenchmarkScore | None = None
    additions: tuple[PromotionCandidate, ...] = ()
    retirements: tuple[str, ...] = ()

    @property
    def due(self) -> bool:
        return self.keptBest is not None and self.keptBest.estimate().value > self.threshold

    def lines(self) -> list[str]:
        """The proposal for this pool, in words."""
        if self.keptBest is None:
            return [f"{self.side}: no kept agent yet, no promotion"]
        best = f"its kept best, {self.keptBest.agent}, scores {percent(self.keptBest.estimate())}"
        if not self.due:
            return [f"{self.side}: no promotion due: {best}, not above {self.threshold:.0%}"]
        fresh = f" ({percent(self.keptBestFresh.estimate())} on fresh seeds)" if self.keptBestFresh else ""
        lines = [f"{self.side}: a promotion is due: {best}{fresh}, above {self.threshold:.0%}"]
        if self.strongest is not None:
            lines.append(f"  the strongest member, {self.strongest.agent}, scores {self.strongest.line()}")
        lines += [f"  would add {candidate.line()}" for candidate in self.additions] or ["  would add no one"]
        retired = ", ".join(self.retirements) or "no one"
        lines.append(f"  would retire {retired} (members every measured {self.side} agent beats)")
        return lines
