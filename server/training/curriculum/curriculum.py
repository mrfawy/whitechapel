import logging
import shutil
from pathlib import Path

from rl.networks import NetworkSpec
from rl.policies import make
from rl.side import Side
from training import paths, train
from training.curriculum.stage import Stage
from training.curriculum.stage_train_request import StageTrainRequest
from training.train_config import SHORT_RUN_EPOCH, SHORT_RUN_EVAL_EPISODES, TrainConfig
from training.trainer import Trainer

log = logging.getLogger(__name__)


class Curriculum:
    """Trains a side up its stages (doc/rl-review.md R6.6): each stage starts
    from the previous stage's network (the first from a new network of
    `network`) and ends once it passes or its budget is spent; the
    network moves on either way, and the summary says which stages passed.

    Its folder, training/curricula/<name>/, holds each finished stage's network
    (<side>/<stage>.pt, its verdict beside it in <stage>.txt), the result
    (<side>.pt) and a summary (<side>-summary.txt):
    a rerun skips the finished stages.
    """

    def __init__(
        self,
        name: str,
        side: Side,
        stages: list[Stage],
        envs: int = TrainConfig.envs,
        network: NetworkSpec = NetworkSpec(),
        seed: int = 0,
        trainer: Trainer[StageTrainRequest] = train.run,
        root: Path | None = None,
    ):
        self.name, self.side, self.stages = name, Side(side), stages
        self.envs, self.network, self.seed = envs, network, seed
        self.trainer = trainer  # injectable for tests
        self.dir = (paths.CURRICULA if root is None else Path(root)) / name

    @staticmethod
    def resultOf(name: str, side: Side, root: Path | None = None) -> Path:
        """Where curriculum `name` leaves the side's network once it is done."""
        return (paths.CURRICULA if root is None else Path(root)) / name / f"{side.value}.pt"

    def result(self) -> Path:
        return self.resultOf(self.name, self.side, self.dir.parent)

    def stagePath(self, stage: Stage) -> Path:
        return self.dir / self.side.value / f"{stage.name}.pt"

    def summaryPath(self) -> Path:
        return self.dir / f"{self.side.value}-summary.txt"

    def run(self) -> Path:
        (self.dir / self.side.value).mkdir(parents=True, exist_ok=True)
        init: Path | None = None
        summary = []
        for i, stage in enumerate(self.stages, start=1):
            done = self.stagePath(stage)
            if done.exists():
                log.info(f"stage {i} {stage.name}: done before, from {done}")
                verdict = done.with_suffix(".txt")
                summary.append(verdict.read_text().strip() if verdict.exists() else f"{stage.name}: done before")
                init = done
                continue
            log.info(
                f"stage {i} {stage.name}: {self.side.value} vs {stage.opponent}, {stage.episode.value}"
                + (f", fixed game {stage.fixedSeed}" if stage.fixedSeed is not None else "")
                + f"; pass at {stage.passAt:.0%} within {stage.budget:,} decisions"
            )
            result = self.trainer(
                StageTrainRequest(
                    config=self.trainConfig(stage, init, i),
                    opponent=make(self.side.opponent, stage.opponent),
                    runPrefix=f"curriculum-{self.name}-{self.side.value}-{i}-{stage.name}",
                    stage=stage,
                )
            )
            # a passed stage hands on the network that passed; otherwise the end of the run
            source = result.best if result.passed else result.last
            shutil.copyfile(source, done)
            verdict = "PASSED" if result.passed else "not passed"
            line = (
                f"{stage.name}: {verdict}, best {result.bestRate:.0%} "
                f"(pass at {stage.passAt:.0%}, random {result.randomRate:.0%})"
            )
            done.with_suffix(".txt").write_text(line + "\n")  # kept for the summary of a resumed run
            log.info(f"stage {i} {line}")
            summary.append(line)
            init = done
        if init is None:
            raise ValueError(f"curriculum {self.name} has no stages")
        shutil.copyfile(init, self.result())
        self.summaryPath().write_text("\n".join(summary) + f"\nresult: {self.result()}\n")
        log.info(f"curriculum {self.name}: {self.side.value} network at {self.result()}")
        return self.result()

    def trainConfig(self, stage: Stage, init: Path | None, index: int) -> TrainConfig:
        """The stage's run: until it passes, from the last stage's network (the
        first from a new one of the curriculum's spec)."""
        return TrainConfig(
            side=self.side,
            opponentLabel=stage.opponent,
            episode=stage.episode,
            passAt=stage.passAt,
            decisions=stage.budget,
            epoch=min(SHORT_RUN_EPOCH, stage.budget),
            envs=self.envs,
            evalEpisodes=SHORT_RUN_EVAL_EPISODES,
            seed=self.seed + index,
            fixedSeed=stage.fixedSeed,
            network=None if init is not None else self.network,
            init=str(init) if init is not None else None,
        )
