from collections.abc import Callable
from pathlib import Path

from whitechapel.core.game import Game
from whitechapel.core.population import Population
from whitechapel.train.imitation import imitate
from whitechapel.train.imitation.demonstrations import Demonstrations
from whitechapel.train.imitation.imitation_result import ImitationResult
from whitechapel.train.imitation.imitation_stage import ImitationStage
from whitechapel.train.imitation.imitation_task import ImitationTask

Recorder = Callable[[Game, ImitationStage, Population, int], Demonstrations]
Learner = Callable[[Game, ImitationTask, Path, Demonstrations], ImitationResult]


class SharedDemonstrations:
    """An Imitator that records the teacher once for every network that copies
    it: networks compared with each other learn from the same decisions, and
    the teacher's games, the slow part, are played once. It keeps the last
    recording only (one stage and population at a time). The
    recording and the learning are imitate's (tests pass fakes)."""

    def __init__(self, record: Recorder = imitate.record, learn: Learner = imitate.learn):
        self.record, self.learn = record, learn
        self.key: tuple[ImitationStage, Population, int] | None = None
        self.demonstrations: Demonstrations | None = None

    def __call__(self, game: Game, task: ImitationTask, out: Path) -> ImitationResult:
        if self.demonstrations is None or self.key != task.recording:
            self.key, self.demonstrations = task.recording, None  # the old recording goes before the new one
            self.demonstrations = self.record(game, task.stage, task.population, task.seed)
        return self.learn(game, task, out, self.demonstrations)
