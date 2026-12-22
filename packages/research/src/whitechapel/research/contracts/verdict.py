from dataclasses import dataclass

from whitechapel.research.contracts.result import Result


@dataclass(frozen=True)
class Verdict:
    """Did a population's player get better? `score` against `bestSoFar` (None:
    nothing to compare with yet, and the result is then level), `noise` two
    standard errors of their difference. After a generation: the new main's
    and the best earlier main's win rates against the population's fixed pool,
    on the same games (the league's verdict); after a warm-up round: agreement
    with the teacher on held-out decisions."""

    population: str
    result: Result
    score: float
    bestSoFar: float | None
    noise: float

    @classmethod
    def judged(cls, population: str, score: float, bestSoFar: float | None, noise: float) -> "Verdict":
        """The verdict by the rule: better or worse only beyond the noise."""
        if bestSoFar is None or abs(score - bestSoFar) <= noise:
            return cls(population, Result.level, score, bestSoFar, noise)
        return cls(population, Result.better if score > bestSoFar else Result.worse, score, bestSoFar, noise)
