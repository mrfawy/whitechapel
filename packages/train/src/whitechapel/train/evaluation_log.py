import logging
import time
from collections.abc import Sequence

from whitechapel.core.metrics import rateKey
from whitechapel.core.side import Side
from whitechapel.train.evaluation import Evaluation
from whitechapel.train.scalar_writer import ScalarWriter
from whitechapel.train.tally import Tally
from whitechapel.train.win_record import WinRecord

log = logging.getLogger(__name__)


class EvaluationLog:
    """A training run's evaluations as they are measured, whatever plays them
    (a PPO run's test envs, an imitation's matches): from the real outcomes, each
    eval opponent's games counted apart in the order of `labels`. The rate is
    that of all their games together (eval/<metric>_rate in TensorBoard), and
    each opponent's is written too (eval/<label>/<metric>_rate); the console
    gets a line. `decisions` and `lastRate` are the latest evaluation's,
    `evaluations` every one, each opponent's record apart (Evaluation), and
    `curve` every evaluation's (decisions, rate)."""

    def __init__(self, writer: ScalarWriter, side: Side, metric: str, baseline: float, labels: Sequence[str]):
        if len(set(labels)) != len(labels):
            raise ValueError(f"the eval opponents are told apart by their labels, and these repeat: {list(labels)}")
        self.writer, self.side, self.metric, self.baseline = writer, side, metric, baseline
        self.labels = list(labels)
        self.decisions = 0  # the learner's decisions at the latest evaluation
        self.lastRate = 0.0
        self.evaluations: list[Evaluation] = []
        self.started = time.time()

    @property
    def curve(self) -> list[tuple[int, float]]:
        """Every evaluation's decisions and rate."""
        return [(evaluation.decisions, evaluation.total.rate) for evaluation in self.evaluations]

    def record(self, decisions: int, perOpponent: Sequence[Tally]) -> WinRecord:
        """An evaluation after `decisions`: each opponent's games, in the order of
        the labels. Returns the learner's record over all of them."""
        evaluation = Evaluation(
            decisions,
            {
                label: tally.record(self.metric, self.side)
                for label, tally in zip(self.labels, perOpponent, strict=True)
            },
        )
        self.evaluations.append(evaluation)
        self.decisions, self.lastRate = decisions, evaluation.total.rate
        key = rateKey(self.metric)
        self.writer.add_scalar(f"eval/{key}", self.lastRate, decisions)
        for label, record in evaluation.opponents.items():
            self.writer.add_scalar(f"eval/{label}/{key}", record.rate, decisions)
        log.info(
            f"{decisions:>8} decisions  {time.time() - self.started:6.0f}s  {self.metric} rate "
            f"{self.lastRate:.1%} (random {self.baseline:.1%}; "
            + ", ".join(f"{label} {record.rate:.1%}" for label, record in evaluation.opponents.items())
            + ")"
        )
        return evaluation.total
