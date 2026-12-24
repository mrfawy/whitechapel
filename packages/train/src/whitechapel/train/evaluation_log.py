import logging
import time
from collections.abc import Sequence

from whitechapel.core.metrics import rateKey
from whitechapel.core.side import Side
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
    `curve` every evaluation's (decisions, rate)."""

    def __init__(self, writer: ScalarWriter, side: Side, metric: str, baseline: float, labels: Sequence[str]):
        self.writer, self.side, self.metric, self.baseline = writer, side, metric, baseline
        self.labels = list(labels)
        self.decisions = 0  # the learner's decisions at the latest evaluation
        self.lastRate = 0.0
        self.curve: list[tuple[int, float]] = []
        self.started = time.time()

    def record(self, decisions: int, perOpponent: Sequence[Tally]) -> WinRecord:
        """An evaluation after `decisions`: each opponent's games, in the order of
        the labels. Returns the learner's record over all of them."""
        total = sum(perOpponent, Tally())
        self.decisions, self.lastRate = decisions, total.rate(self.metric, self.side)
        rates = {
            label: tally.rate(self.metric, self.side) for label, tally in zip(self.labels, perOpponent, strict=True)
        }
        key = rateKey(self.metric)
        self.writer.add_scalar(f"eval/{key}", self.lastRate, decisions)
        for label, rate in rates.items():
            self.writer.add_scalar(f"eval/{label}/{key}", rate, decisions)
        self.curve.append((decisions, self.lastRate))
        log.info(
            f"{decisions:>8} decisions  {time.time() - self.started:6.0f}s  {self.metric} rate "
            f"{self.lastRate:.1%} (random {self.baseline:.1%}; "
            + ", ".join(f"{label} {rate:.1%}" for label, rate in rates.items())
            + ")"
        )
        return WinRecord(self.lastRate * total.games, total.games)
