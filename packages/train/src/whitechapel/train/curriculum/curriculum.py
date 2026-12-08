import logging
from pathlib import Path

from whitechapel.agents.networks import NetworkSpec
from whitechapel.core.game import Game
from whitechapel.core.side import Side
from whitechapel.train import paths
from whitechapel.train.imitation import imitate
from whitechapel.train.imitation.imitation_stage import ImitationStage
from whitechapel.train.imitation.imitator import Imitator
from whitechapel.train.imports import playerName

log = logging.getLogger(__name__)


class Curriculum:
    """A side's warm-up (doc/rl-review.md R6.6): a new network of `network`
    copies the side's sensible bot in `game`, or the league's import of the side
    (`stage`). Its folder,
    training/curricula/<name>/, holds the result (<side>.pt, the league's base
    network) and its verdict (<side>.txt). A side whose network is there is
    done: it is never trained again, so a resumed league keeps its base
    networks."""

    def __init__(
        self,
        game: Game,
        name: str,
        side: Side,
        stage: ImitationStage,
        network: NetworkSpec = NetworkSpec(),
        seed: int = 0,
        imitator: Imitator = imitate.run,
        root: Path | None = None,
    ):
        self.game, self.name, self.side, self.stage = game, name, side, stage
        self.network, self.seed = network, seed
        self.imitator = imitator  # injectable for tests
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
        stage = self.stage
        log.info(f"warm-up {self.name}: a new {self.side.value} network copies {playerName(stage.teacher)}")
        result = self.imitator(self.game, stage, self.side, self.network, self.seed, self.result())
        verdict = "PASSED" if result.passed else "not passed"
        line = (
            f"{stage.name}: {verdict}, {result.rate:.0%} against {', '.join(map(playerName, stage.opponents))} "
            f"({playerName(stage.teacher)} {result.teacherRate:.0%}, pass at {stage.passShare:.0%} of it), "
            f"its moves {result.agreement:.0%} of the time"
        )
        self.verdictPath().write_text(line + "\n")
        log.info(f"warm-up {self.name}: {line}")
        return self.result()
