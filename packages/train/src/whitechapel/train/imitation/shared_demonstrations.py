from collections.abc import Callable
from pathlib import Path

from whitechapel.agents.networks import NetworkSpec
from whitechapel.core.game import Game
from whitechapel.core.side import Side
from whitechapel.train.imitation import imitate
from whitechapel.train.imitation.demonstrations import Demonstrations
from whitechapel.train.imitation.imitation_result import ImitationResult
from whitechapel.train.imitation.imitation_stage import ImitationStage

Recorder = Callable[[Game, ImitationStage, Side, int], Demonstrations]
Learner = Callable[[Game, ImitationStage, Side, NetworkSpec, int, Path, Demonstrations], ImitationResult]


class SharedDemonstrations:
    """An Imitator that records the teacher once for every network that copies
    it: networks compared with each other learn from the same decisions, and
    the teacher's games, the slow part, are played once. It keeps the last
    recording only (one stage and side at a time). The
    recording and the learning are imitate's (tests pass fakes)."""

    def __init__(self, record: Recorder = imitate.record, learn: Learner = imitate.learn):
        self.record, self.learn = record, learn
        self.key: tuple[ImitationStage, Side, int] | None = None
        self.demonstrations: Demonstrations | None = None

    def __call__(
        self, game: Game, stage: ImitationStage, side: Side, network: NetworkSpec, seed: int, out: Path
    ) -> ImitationResult:
        if self.demonstrations is None or self.key != (stage, side, seed):
            self.key, self.demonstrations = (stage, side, seed), None  # the old recording goes before the new one
            self.demonstrations = self.record(game, stage, side, seed)
        return self.learn(game, stage, side, network, seed, out, self.demonstrations)
