import logging
import time

from rl.side import Side
from rl.single_agent import SingleAgentEnv
from training.env_tallies import EnvTallies
from training.metric import Metric
from training.scalar_writer import ScalarWriter

log = logging.getLogger(__name__)


class EvaluationTracker:
    """A training run's evaluations, from the real outcomes the test envs
    counted, not from returns (shaping can push a lost game's return above 0).

    Tianshou calls `beforeTest` before each evaluation (its test_fn: the envs'
    tallies start from zero) and `evaluate` after it (its compute_score_fn: the
    rate, written to TensorBoard and the console). `decisions` and `lastRate`
    are those of the latest evaluation, `curve` every evaluation's (decisions,
    rate)."""

    def __init__(
        self, testEnvs: EnvTallies, writer: ScalarWriter, side: Side, metric: Metric, baseline: float, passAt: float
    ):
        self.testEnvs, self.writer = testEnvs, writer
        self.side, self.metric = side, metric
        self.baseline, self.passAt = baseline, passAt
        self.decisions = 0  # the learner's decisions so far
        self.lastRate = 0.0
        self.curve: list[tuple[int, float]] = []
        self.started = time.time()

    def beforeTest(self, epoch: int, decisions: int | None) -> None:
        self.decisions = decisions or 0
        for tally in SingleAgentEnv.TALLIES:
            self.testEnvs.set_env_attr(tally, 0)

    def evaluate(self, stats: object) -> float:
        finished, jackWins, arrests = (sum(self.testEnvs.get_env_attr(tally)) for tally in SingleAgentEnv.TALLIES)
        self.lastRate = self.metric.rate(self.side, finished, jackWins, arrests)
        self.writer.add_scalar(f"eval/{self.metric.rateKey}", self.lastRate, self.decisions)
        self.curve.append((self.decisions, self.lastRate))
        log.info(
            f"{self.decisions:>8} decisions  {time.time() - self.started:6.0f}s  {self.metric.value} rate "
            f"{self.lastRate:.1%} (random {self.baseline:.1%}, pass at {self.passAt:.1%})"
        )
        return self.lastRate
