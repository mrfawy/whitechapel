import logging
import time
from pathlib import Path

from whitechapel.core.metrics import rateKey
from whitechapel.train.env_tallies import EnvTallies
from whitechapel.train.learner_tally import LearnerTally
from whitechapel.train.pass_bar import PassBar
from whitechapel.train.run_evaluation import RunEvaluation
from whitechapel.train.scalar_writer import ScalarWriter

log = logging.getLogger(__name__)


class EvaluationTracker:
    """A training run's evaluations, from the real outcomes the test envs
    counted, not from returns (shaping can push a lost game's return above 0).

    Tianshou calls `beforeTest` before each evaluation (its test_fn: the envs'
    tallies start from zero) and `evaluate` after it (its compute_score_fn: the
    rate, written to TensorBoard and the console). `decisions` and `lastRate`
    are those of the latest evaluation, `curve` every evaluation's (decisions,
    rate)."""

    def __init__(self, testEnvs: EnvTallies, writer: ScalarWriter, bar: PassBar):
        self.testEnvs, self.writer, self.bar = testEnvs, writer, bar
        self.decisions = 0  # the learner's decisions so far
        self.lastRate = 0.0
        self.curve: list[tuple[int, float]] = []
        self.started = time.time()

    def beforeTest(self, epoch: int, decisions: int | None) -> None:
        self.decisions = decisions or 0
        self.testEnvs.set_env_attr("tally", LearnerTally())

    def evaluate(self, stats: object) -> float:
        tally = sum(self.testEnvs.get_env_attr("tally"), LearnerTally())
        self.lastRate = tally.rate(self.bar.metric)
        self.writer.add_scalar(f"eval/{rateKey(self.bar.metric)}", self.lastRate, self.decisions)
        self.curve.append((self.decisions, self.lastRate))
        log.info(
            f"{self.decisions:>8} decisions  {time.time() - self.started:6.0f}s  {self.bar.metric} rate "
            f"{self.lastRate:.1%} (random {self.bar.baseline:.1%}, pass at {self.bar.passAt:.1%})"
        )
        return self.lastRate

    def result(self, best: Path) -> RunEvaluation:
        """The run's evaluations once it ends, `best` its best evaluation's checkpoint."""
        bestRate = max((rate for _, rate in self.curve), default=0.0)
        log.info(
            f"{'PASS' if self.bar.passed(bestRate) else 'FAIL'}: best {self.bar.metric} rate {bestRate:.1%}, "
            f"pass at {self.bar.passAt:.1%} (random {self.bar.baseline:.1%})"
        )
        return RunEvaluation(best, bestRate, self.bar.baseline, self.bar.passAt, self.lastRate, tuple(self.curve))
