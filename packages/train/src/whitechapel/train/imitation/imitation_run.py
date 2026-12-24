import logging
import shutil
from pathlib import Path
from typing import Any

from whitechapel.core.game import Game
from whitechapel.core.metrics import rateKey
from whitechapel.train.evaluation_log import EvaluationLog
from whitechapel.train.imitation.student import Student
from whitechapel.train.imports import playerName
from whitechapel.train.match_evaluation import matchTallies
from whitechapel.train.run_outputs import BEST, LAST, RunOutputs
from whitechapel.train.tally import Tally

log = logging.getLogger(__name__)


class ImitationRun:
    """An imitate run's outputs and evaluations, round by round: after each
    round its network is the run's last checkpoint (which the next round plays
    from), evaluated against the run's eval opponents in matches, and kept as
    its best when no round before did better. Its teacher plays the same
    evaluation games once, the copy's yardstick."""

    def __init__(self, game: Game, outputs: RunOutputs, evaluations: EvaluationLog):
        self.game, self.outputs, self.evaluations = game, outputs, evaluations
        self.config = outputs.request.config
        self.bestRate: float | None = None

    def teacherRate(self, teacher: str) -> float:
        """The teacher's rate on the evaluation games, in TensorBoard as eval/teacher_<metric>_rate."""
        tallies = matchTallies(self.game, self.config, teacher)
        rate = sum(tallies, Tally()).rate(self.config.metric, self.config.side)
        self.outputs.writer.add_scalar(f"eval/teacher_{rateKey(self.config.metric)}", rate, 0)
        log.info(f"the teacher, {playerName(teacher)}, has a {self.config.metric} rate of {rate:.1%}")
        return rate

    def roundDone(self, student: Student, meta: dict[str, Any]) -> Path:
        """The round's network saved as the run's last, evaluated, and copied to
        its best when it is; returns where it is, for the next round to play."""
        last = self.outputs.folder / LAST
        networks = (student.actor, student.critic)
        self.outputs.save(LAST, networks, self.evaluations, **meta)  # the matches play it from there
        record = self.evaluations.record(meta["decisions"], matchTallies(self.game, self.config, str(last)))
        self.outputs.save(LAST, networks, self.evaluations, **meta)  # its record now holds the round's rate
        if self.bestRate is None or record.rate > self.bestRate:
            self.bestRate = record.rate
            shutil.copyfile(last, self.outputs.folder / BEST)
        return last
