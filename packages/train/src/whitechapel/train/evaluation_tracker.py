import logging
import time
from collections.abc import Sequence

from whitechapel.core.metrics import rateKey
from whitechapel.core.side import Side
from whitechapel.train.env_tallies import EnvTallies
from whitechapel.train.pass_bar import PassBar
from whitechapel.train.scalar_writer import ScalarWriter
from whitechapel.train.tally import Tally

log = logging.getLogger(__name__)


class EvaluationTracker:
    """A training run's evaluations, from the real outcomes the test envs
    counted, not from returns: a return mixes in the game's event rewards.

    Tianshou calls `beforeTest` before each evaluation (its test_fn: the envs'
    tallies start from zero) and `evaluate` after it (its compute_score_fn: the
    rate, written to TensorBoard and the console). The test envs count each
    opponent's games apart, in the order of `labels`; the rate is that of all
    their games together, the opponents drawn by weight (eval/<metric>_rate),
    and each opponent's is written too (eval/<label>/<metric>_rate).
    `decisions` and `lastRate` are those of the latest evaluation, `curve`
    every evaluation's (decisions, rate)."""

    def __init__(self, testEnvs: EnvTallies, writer: ScalarWriter, side: Side, bar: PassBar, labels: Sequence[str]):
        self.testEnvs, self.writer = testEnvs, writer
        self.side, self.metric = side, bar.metric
        self.baseline, self.passAt = bar.baseline, bar.passAt
        self.labels = list(labels)
        self.decisions = 0  # the learner's decisions so far
        self.lastRate = 0.0
        self.curve: list[tuple[int, float]] = []
        self.started = time.time()

    def beforeTest(self, epoch: int, decisions: int | None) -> None:
        self.decisions = decisions or 0
        self.testEnvs.set_env_attr("tallies", [Tally() for _ in self.labels])

    def evaluate(self, stats: object) -> float:
        perOpponent = self._perOpponent()
        self.lastRate = sum(perOpponent, Tally()).rate(self.metric, self.side)
        rates = {
            label: tally.rate(self.metric, self.side) for label, tally in zip(self.labels, perOpponent, strict=True)
        }
        key = rateKey(self.metric)
        self.writer.add_scalar(f"eval/{key}", self.lastRate, self.decisions)
        for label, rate in rates.items():
            self.writer.add_scalar(f"eval/{label}/{key}", rate, self.decisions)
        self.curve.append((self.decisions, self.lastRate))
        log.info(
            f"{self.decisions:>8} decisions  {time.time() - self.started:6.0f}s  {self.metric} rate "
            f"{self.lastRate:.1%} (random {self.baseline:.1%}, pass at {self.passAt:.1%}; "
            + ", ".join(f"{label} {rate:.1%}" for label, rate in rates.items())
            + ")"
        )
        return self.lastRate

    def _perOpponent(self) -> list[Tally]:
        """Each opponent's games in this evaluation, from every test env's tallies, in the order of `labels`."""
        return [sum(column, Tally()) for column in zip(*self.testEnvs.get_env_attr("tallies"), strict=True)]
