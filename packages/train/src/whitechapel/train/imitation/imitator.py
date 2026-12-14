from pathlib import Path
from typing import Protocol

from whitechapel.core.game import Game
from whitechapel.train.imitation.imitation_result import ImitationResult
from whitechapel.train.imitation.imitation_task import ImitationTask


class Imitator(Protocol):
    """What makes a network copy a teacher in `game` (an ImitationTask):
    train.imitation.imitate.run, or a stand-in in tests. It saves the new
    network (a checkpoint) at `out`."""

    def __call__(self, game: Game, task: ImitationTask, out: Path, /) -> ImitationResult: ...
