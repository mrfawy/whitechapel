import logging
import time
from collections.abc import Mapping, Sequence

from thoth.core.metrics import rateKey
from thoth.core.side import Side
from thoth.train.evaluation import Evaluation
from thoth.train.scalar_writer import ScalarWriter
from thoth.train.tally import Tally
from thoth.train.win_record import WinRecord

log = logging.getLogger(__name__)


class EvaluationLog:
    """A training run's evaluations as they are measured, whatever its
    objective (train/run_evaluator.py): from the real outcomes of its
    evaluation games, each eval opponent's counted apart in the order of `labels`. The rate is
    that of all their games together (eval/<metric>_rate in TensorBoard), and
    each opponent's is written too (eval/<label>/<metric>_rate), and, when the
    learner took several seats (a symmetric game's), each seat's
    (eval/seat/<seat>/<metric>_rate); the console gets a line. `decisions` and `lastRate` are the latest evaluation's,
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

    def record(
        self, decisions: int, perOpponent: Sequence[Tally], perSeat: Mapping[str, Tally] | None = None
    ) -> WinRecord:
        """An evaluation after `decisions`: each opponent's games, in the order of
        the labels, and each seat's (by its value), all as the learner's side
        counts them. Returns the learner's record over all of them."""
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
        seats = self._seatRates(perSeat or {})
        for seat, rate in seats.items():
            self.writer.add_scalar(f"eval/seat/{seat}/{key}", rate, decisions)
        log.info(
            f"{decisions:>8} decisions  {time.time() - self.started:6.0f}s  {self.metric} rate "
            f"{self.lastRate:.1%} (random {self.baseline:.1%}; "
            + ", ".join(f"{label} {record.rate:.1%}" for label, record in evaluation.opponents.items())
            + "".join(f"; as {seat} {rate:.1%}" for seat, rate in seats.items())
            + ")"
        )
        return evaluation.total

    def _seatRates(self, perSeat: Mapping[str, Tally]) -> dict[str, float]:
        """Each seat's rate by its value, when the learner took several; none when it took one (its side's)."""
        if len(perSeat) <= 1:
            return {}
        return {seat: tally.rate(self.metric, self.side) for seat, tally in perSeat.items()}
