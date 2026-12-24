from collections.abc import Callable

from whitechapel.core.game import Game
from whitechapel.train.imitation import imitate
from whitechapel.train.imitation.demonstrations import Demonstrations
from whitechapel.train.imitation.imitation_task import ImitationTask
from whitechapel.train.train_request import TrainRequest
from whitechapel.train.train_result import TrainResult

Recorder = Callable[[Game, ImitationTask], Demonstrations]
Imitation = Callable[[TrainRequest, Demonstrations], TrainResult]


class SharedDemonstrations:
    """A trainer of imitate runs (train.trainer.Trainer) that records the teacher
    once for every network that copies it: networks compared with each other
    learn from the same decisions, and the teacher's games, the slow part, are
    played once. It keeps the last recording only (one stage and side at a
    time). The recording and the run are imitate's (tests pass fakes)."""

    def __init__(self, record: Recorder = imitate.record, imitation: Imitation = imitate.run):
        self.record, self.imitation = record, imitation
        self.key: tuple | None = None
        self.demonstrations: Demonstrations | None = None

    def __call__(self, request: TrainRequest) -> TrainResult:
        task = ImitationTask.of(request.game, request.config)
        if self.demonstrations is None or self.key != task.recording:
            self.key, self.demonstrations = task.recording, None  # the old recording goes before the new one
            self.demonstrations = self.record(request.game, task)
        return self.imitation(request, self.demonstrations)
