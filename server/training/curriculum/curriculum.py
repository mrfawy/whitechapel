import shutil
from collections.abc import Callable
from pathlib import Path

from rl.networks import NetworkSpec
from rl.policies import make
from rl.side import Side
from training import paths, train
from training.curriculum.stage import Stage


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
        envs: int = 7,
        network: NetworkSpec = NetworkSpec(),
        seed: int = 0,
        trainer: Callable = train.run,
        log: Callable = print,
        root: Path | None = None,
    ):
        self.name, self.side, self.stages = name, Side(side), stages
        self.envs, self.network, self.seed = envs, network, seed
        self.trainer, self.log = trainer, log  # the trainer is injectable for tests
        self.dir = (paths.CURRICULA if root is None else Path(root)) / name

    def result(self) -> Path:
        return self.dir / f"{self.side.value}.pt"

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
                self.log(f"stage {i} {stage.name}: done before, from {done}")
                verdict = done.with_suffix(".txt")
                summary.append(verdict.read_text().strip() if verdict.exists() else f"{stage.name}: done before")
                init = done
                continue
            self.log(
                f"stage {i} {stage.name}: {self.side.value} vs {stage.opponent}, {stage.episode.value}"
                + (f", fixed game {stage.fixedSeed}" if stage.fixedSeed is not None else "")
                + f"; pass at {stage.passAt:.0%} within {stage.budget:,} decisions"
            )
            result = self.trainer(
                self.trainArgs(stage, init, i),
                make(self.side.opponent, stage.opponent),
                runPrefix=f"curriculum-{self.name}-{self.side.value}-{i}-{stage.name}",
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
            self.log(f"stage {i} {line}")
            summary.append(line)
            init = done
        shutil.copyfile(init, self.result())
        self.summaryPath().write_text("\n".join(summary) + f"\nresult: {self.result()}\n")
        self.log(f"curriculum {self.name}: {self.side.value} network at {self.result()}")
        return self.result()

    def trainArgs(self, stage: Stage, init: Path | None, index: int):
        argv = [
            "--side",
            self.side.value,
            "--opponent",
            stage.opponent,
            "--episode",
            stage.episode.value,
            "--pass-at",
            str(stage.passAt),
            "--decisions",
            str(stage.budget),
            "--epoch",
            str(min(10_000, stage.budget)),
            "--envs",
            str(self.envs),
            "--eval-episodes",
            "40",
            "--seed",
            str(self.seed + index),
        ]
        if stage.fixedSeed is not None:
            argv += ["--fixed-seed", str(stage.fixedSeed)]
        if init is not None:
            argv += ["--init", str(init)]
        else:
            argv += ["--net", self.network.kind.value, "--hidden", str(self.network.hidden)]
            argv += ["--layers", str(self.network.layers)]
        return train.parseArgs(argv)
