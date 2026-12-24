import logging
import shutil
from dataclasses import replace
from pathlib import Path

from whitechapel.core.game import Game
from whitechapel.core.side import Side
from whitechapel.train import paths, train
from whitechapel.train.curriculum.verdict import PASS_SHARE, copyPassed
from whitechapel.train.imitation.imitation_stage import ImitationStage
from whitechapel.train.imports import playerName
from whitechapel.train.train_config import TrainConfig
from whitechapel.train.train_request import TrainRequest
from whitechapel.train.trainer import Trainer

log = logging.getLogger(__name__)


class Curriculum:
    """A side's warm-up (doc/rl-review.md R6.6): an imitate run (`config`,
    curriculum/stages.py) in `game`, whose network copies the side's teacher.
    Its folder, training/curricula/<name>/, holds the run (runs/<run>/) and its
    result (<side>.pt, the league's base network: the run's last network) with
    its verdict (<side>.txt). A side whose network is there is done: it is
    never trained again, so a resumed league keeps its base networks; a run
    stopped midway leaves no network there."""

    def __init__(
        self,
        game: Game,
        name: str,
        config: TrainConfig,
        trainer: Trainer[TrainRequest] = train.run,
        root: Path | None = None,
    ):
        self.game, self.name, self.side = game, name, config.side
        self.config = replace(config, runLabel=f"warm-up-{name}")
        self.trainer = trainer  # injectable for tests
        self.dir = (paths.CURRICULA if root is None else Path(root)) / name

    @staticmethod
    def resultOf(name: str, side: Side, root: Path | None = None) -> Path:
        """Where curriculum `name` leaves the side's network once it is done."""
        return (paths.CURRICULA if root is None else Path(root)) / name / f"{side.value}.pt"

    def result(self) -> Path:
        return self.resultOf(self.name, self.side, self.dir.parent)

    def verdictPath(self) -> Path:
        return self.result().with_suffix(".txt")

    def run(self) -> Path:
        if self.result().exists():
            log.info(f"warm-up {self.name}: {self.side.value} done before, {self.result()}")
            return self.result()
        teacher = self.config.imitate.teacher or ""
        log.info(f"warm-up {self.name}: a new {self.side.value} network copies {playerName(teacher)}")
        result = self.trainer(TrainRequest(game=self.game, config=self.config, checkpoints=self.dir / "runs"))
        self.result().parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(result.last, self.result())
        verdict = "PASSED" if copyPassed(result) else "not passed"
        opponents = ", ".join(playerName(opponent.spec) for opponent in self.config.evaluated)
        line = (
            f"{ImitationStage.nameOf(teacher)}: {verdict}, {result.lastRate:.0%} against {opponents} "
            f"({playerName(teacher)} {result.teacherRate or 0.0:.0%}, pass at {PASS_SHARE:.0%} of it), "
            f"its moves {result.agreement or 0.0:.0%} of the time"
        )
        self.verdictPath().write_text(line + "\n")
        log.info(f"warm-up {self.name}: {line}")
        return self.result()
