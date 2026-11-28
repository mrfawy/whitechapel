"""Elo ratings and prioritised opponent sampling (doc/rl-review.md R6.3)."""

from typing import List, Tuple

START = 1000.0
K = 32.0


def expected(jack: float, police: float) -> float:
    """Elo's expected score for Jack (his expected share of games won)."""
    return 1.0 / (1.0 + 10 ** ((police - jack) / 400.0))


def update(jack: float, police: float, jackScore: float, k: float = K) -> Tuple[float, float]:
    """New ratings after a match where Jack won `jackScore` of the games (0..1)."""
    delta = k * (jackScore - expected(jack, police))
    return jack + delta, police - delta


def winChance(learner: float, opponent: float) -> float:
    """The learner's predicted chance of beating an opponent, whichever side it plays."""
    return 1.0 / (1.0 + 10 ** ((opponent - learner) / 400.0))


def opponentWeights(learner: float, opponents: List[float], oldShare: float = 0.2) -> List[float]:
    """Sampling weights over the opponents: prioritised fictitious self-play
    (weight (1 - p)^2, p = the learner's chance of beating it, so harder opponents
    come up more), mixed with a uniform share so no opponent is ever forgotten."""
    if not opponents:
        return []
    hard = [(1.0 - winChance(learner, r)) ** 2 for r in opponents]
    total = sum(hard)
    if total == 0:  # the learner out-rates everyone hopelessly: no preference
        hard, total = [1.0] * len(opponents), float(len(opponents))
    uniform = 1.0 / len(opponents)
    return [(1 - oldShare) * h / total + oldShare * uniform for h in hard]
