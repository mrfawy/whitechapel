import logging
from pathlib import Path

from whitechapel.core.game import Game
from whitechapel.core.population import Population
from whitechapel.train import paths
from whitechapel.train.imitation import imitate
from whitechapel.train.imitation.imitation_result import ImitationResult
from whitechapel.train.imitation.imitation_task import ImitationTask
from whitechapel.train.imitation.imitator import Imitator
from whitechapel.train.imitation.round_record import RoundRecord
from whitechapel.train.imports import playerName

log = logging.getLogger(__name__)


class Curriculum:
    """A population's warm-up (doc/rl-review.md R6.6): a new network copies the
    population's teacher in `game` (`task`). Its folder,
    training/curricula/<name>/, holds the result (<population>.pt, the league's
    base network) and its verdict (<population>.txt). A population whose network
    is there is done: it is never trained again, so a resumed league keeps its
    base networks."""

    def __init__(
        self,
        game: Game,
        name: str,
        task: ImitationTask,
        imitator: Imitator = imitate.run,
        root: Path | None = None,
    ):
        self.game, self.name, self.task = game, name, task
        self.population, self.stage = task.population, task.stage
        self.imitator = imitator  # injectable for tests
        self.dir = (paths.CURRICULA if root is None else Path(root)) / name

    @staticmethod
    def resultOf(name: str, population: Population, root: Path | None = None) -> Path:
        """Where curriculum `name` leaves the population's network once it is done."""
        return (paths.CURRICULA if root is None else Path(root)) / name / f"{population.name}.pt"

    def result(self) -> Path:
        return self.resultOf(self.name, self.population, self.dir.parent)

    def verdictPath(self) -> Path:
        return self.result().with_suffix(".txt")

    def run(self) -> Path:
        """The whole warm-up (its rules end its rounds), unless it is done."""
        if self.result().exists():
            log.info(f"warm-up {self.name}: {self.population.name} done before, {self.result()}")
            return self.result()
        stage = self.stage
        log.info(f"warm-up {self.name}: a new {self.population.name} network copies {playerName(stage.teacher)}")
        self._judge(self.imitator(self.game, self.task, self.result()))
        return self.result()

    def nextRound(self) -> RoundRecord | None:
        """One more round of the warm-up, saved for the next (None: it is done)."""
        if self.result().exists():
            return None
        return imitate.runRound(self.game, self.task, imitate.roundsOf(self.result()))

    def rounds(self) -> list[RoundRecord]:
        """The rounds finished so far (none once the warm-up is done)."""
        return imitate.roundsOf(self.result()).records()

    def finish(self) -> Path:
        """The warm-up's network from its last finished round, measured, unless it is done."""
        if not self.result().exists():
            self._judge(imitate.finish(self.game, self.task, imitate.roundsOf(self.result()), self.result()))
        return self.result()

    def _judge(self, result: ImitationResult) -> None:
        """The verdict next to the network: whether it plays as well as its teacher's share."""
        stage = self.stage
        verdict = "PASSED" if result.passed else "not passed"
        line = (
            f"{stage.name}: {verdict}, {result.rate:.0%} against {', '.join(map(playerName, stage.opponents))} "
            f"({playerName(stage.teacher)} {result.teacherRate:.0%}, pass at {stage.passShare:.0%} of it), "
            f"its moves {result.agreement:.0%} of the time"
        )
        self.verdictPath().write_text(line + "\n")
        log.info(f"warm-up {self.name}: {line}")
