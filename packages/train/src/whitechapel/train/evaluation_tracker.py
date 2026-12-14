import logging
import time

from whitechapel.core.metrics import rateKey
from whitechapel.core.side import Side
from whitechapel.train.env_tallies import EnvTallies
from whitechapel.train.pass_bar import PassBar
from whitechapel.train.scalar_writer import ScalarWriter
from whitechapel.train.tally import Tally

log = logging.getLogger(__name__)


class EvaluationTracker:
    """A training run's evaluations, from the real outcomes the test envs
    counted, not from returns (shaping can push a lost game's return above 0).

    Tianshou calls `beforeTest` before each evaluation (its test_fn: the envs'
    tallies start from zero) and `evaluate` after it (its compute_score_fn: the
    rate, written to TensorBoard and the console). `decisions` and `lastRate`
    are those of the latest evaluation, `curve` every evaluation's (decisions,
    rate)."""

    def __init__(self, testEnvs: EnvTallies, writer: ScalarWriter, side: Side, bar: PassBar):
        self.testEnvs, self.writer = testEnvs, writer
        self.side, self.metric = side, bar.metric
        self.baseline, self.passAt = bar.baseline, bar.passAt
        self.decisions = 0  # the learner's decisions so far
        self.lastRate = 0.0
        self.curve: list[tuple[int, float]] = []
        self.started = time.time()

    def beforeTest(self, epoch: int, decisions: int | None) -> None:
        self.decisions = decisions or 0
        self.testEnvs.set_env_attr("tally", Tally())

    def evaluate(self, stats: object) -> float:
        tally = sum(self.testEnvs.get_env_attr("tally"), Tally())
        self.lastRate = tally.rate(self.metric, self.side)
        self.writer.add_scalar(f"eval/{rateKey(self.metric)}", self.lastRate, self.decisions)
        self.curve.append((self.decisions, self.lastRate))
        log.info(
            f"{self.decisions:>8} decisions  {time.time() - self.started:6.0f}s  {self.metric} rate "
            f"{self.lastRate:.1%} (random {self.baseline:.1%}, pass at {self.passAt:.1%})"
        )
        return self.lastRate
