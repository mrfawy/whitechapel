import logging
import shutil
from pathlib import Path
from typing import Any

from whitechapel.agents.paths import portable
from whitechapel.core.game import Game
from whitechapel.core.metrics import rateKey
from whitechapel.telemetry.trace_files import writeTrace
from whitechapel.train.evaluation_games import EvaluationGames
from whitechapel.train.evaluation_log import EvaluationLog
from whitechapel.train.imitation.student import Student
from whitechapel.train.imports import playerName
from whitechapel.train.match_evaluation import evaluationGames
from whitechapel.train.run_outputs import BEST, LAST, TEACHER_TRACE, RunOutputs
from whitechapel.train.tally import Tally

log = logging.getLogger(__name__)


class ImitationRun:
    """An imitate run's outputs and evaluations, round by round: after each
    round its network is saved as the evaluation's checkpoint
    (evaluations/<decisions>.pt, its decisions the ones it learned from, as a
    PPO run's are the ones it played), which the evaluation's matches against
    the run's eval opponents play; then as the run's last (which the next
    round plays from), and as its best when no round before did better. Its
    teacher plays the same evaluation games once, the copy's yardstick. With
    the run's telemetry on, each evaluation's games are traced
    (traces/eval-<decisions>, the learner named by that checkpoint), and the
    teacher's (traces/teacher: its games are no evaluation's, but on the same
    seeds, so a probe can set them next to any round's)."""

    def __init__(self, game: Game, outputs: RunOutputs, evaluations: EvaluationLog):
        self.game, self.outputs, self.evaluations = game, outputs, evaluations
        self.config = outputs.request.config
        self.bestRate: float | None = None

    def teacherRate(self, teacher: str) -> float:
        """The teacher's rate on the evaluation games, in TensorBoard as eval/teacher_<metric>_rate."""
        played = evaluationGames(self.game, self.config, teacher)
        self._writeTrace(played, TEACHER_TRACE, self.outputs.teacherTrace())
        rate = sum(played.tallies, Tally()).rate(self.config.metric, self.config.side)
        self.outputs.writer.add_scalar(f"eval/teacher_{rateKey(self.config.metric)}", rate, 0)
        log.info(f"the teacher, {playerName(teacher)}, has a {self.config.metric} rate of {rate:.1%}")
        return rate

    def roundDone(self, student: Student, meta: dict[str, Any]) -> Path:
        """The round's network saved as its evaluation's checkpoint, evaluated,
        saved again with the round's rate and as the run's last, and copied to
        its best when it is; returns the last, for the next round to play."""
        decisions, networks = meta["decisions"], (student.actor, student.critic)
        checkpoint = self.outputs.saveEvaluation(decisions, networks, self.evaluations, **meta)  # the matches play it
        played = evaluationGames(self.game, self.config, portable(checkpoint))
        record = self.evaluations.record(decisions, played.tallies)
        self._writeTrace(played, RunOutputs.traceName(decisions), self.outputs.evaluationTrace(decisions))
        self.outputs.saveEvaluation(decisions, networks, self.evaluations, **meta)  # its record holds its rate now
        self.outputs.save(LAST, networks, self.evaluations, **meta)
        last = self.outputs.folder / LAST
        if self.bestRate is None or record.rate > self.bestRate:
            self.bestRate = record.rate
            shutil.copyfile(last, self.outputs.folder / BEST)
        return last

    @staticmethod
    def _writeTrace(played: EvaluationGames, name: str, base: Path) -> None:
        """The matches' games as the trace `name` at `base`, if they were traced."""
        trace = played.trace(name)
        if trace is not None:
            writeTrace(trace, base)
