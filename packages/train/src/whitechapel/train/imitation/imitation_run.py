import logging
from pathlib import Path
from typing import Any

from whitechapel.core.metrics import rateKey
from whitechapel.train.imitation.student import Student
from whitechapel.train.imports import playerName
from whitechapel.train.run_evaluator import RunEvaluator
from whitechapel.train.run_outputs import LAST, TEACHER_TRACE

log = logging.getLogger(__name__)


class ImitationRun:
    """An imitate run's evaluations, round by round, as every run's are
    (train/run_evaluator.py): after each round its network is evaluated, its
    decisions the ones it learned from (as a PPO run's are the ones it
    played), then saved as the run's last, which the next round plays from.
    Its teacher plays the same evaluation games once, the copy's yardstick,
    traced with the run's telemetry on (traces/teacher: its games are no
    evaluation's, but on the same seeds, so a probe can set them next to any
    round's)."""

    def __init__(self, evaluator: RunEvaluator):
        self.evaluator = evaluator
        self.outputs, self.config = evaluator.outputs, evaluator.outputs.request.config

    def teacherRate(self, teacher: str) -> float:
        """The teacher's rate on the evaluation games, in TensorBoard as eval/teacher_<metric>_rate."""
        rate = self.evaluator.played(teacher, TEACHER_TRACE).total.rate(self.config.metric, self.config.side)
        self.outputs.writer.add_scalar(f"eval/teacher_{rateKey(self.config.metric)}", rate, 0)
        log.info(f"the teacher, {playerName(teacher)}, has a {self.config.metric} rate of {rate:.1%}")
        return rate

    def roundDone(self, student: Student, meta: dict[str, Any]) -> Path:
        """The round's network evaluated and saved as the run's last; returns
        the last, for the next round to play."""
        networks = (student.actor, student.critic)
        self.evaluator.evaluate(meta["decisions"], networks, **meta)
        self.outputs.save(LAST, networks, self.evaluator.evaluations, **meta)
        return self.outputs.folder / LAST
