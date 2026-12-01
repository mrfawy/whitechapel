import shutil
from collections.abc import Callable, Iterable
from pathlib import Path
from types import SimpleNamespace

from rl.policies import checkpointPath
from rl.side import Side
from training.league.models import Role
from training.train_result import TrainResult

EXPLOITER_SUFFIX = "-exploiter"  # the league's run prefix for an exploiter: league-<name>-g<N>-exploiter


class FakeTrainer:
    """Stands in for training.train.run: the snapshot is a copy of the
    checkpoint training starts from (--init), saved as <root>/<run>/last.pt with
    run = "<runPrefix>-<side>", as a real run is named after its prefix and side.

    `rate`: the run's last evaluation rate, a number or `rate(generation, side,
    role)`. `failOnce`: (generation, side, role) triples whose first run crashes.
    `calls` records every call (also the crashed ones): args, mix, runPrefix,
    generation, side, role (read from the run prefix)."""

    def __init__(
        self,
        root: Path,
        rate: float | Callable[[int, Side, Role], float] = 0.5,
        randomRate: float = 0.1,
        failOnce: Iterable[tuple[int, Side, Role]] = (),
    ):
        self.root = Path(root)
        self.rate = rate
        self.randomRate = randomRate
        self.failOnce = set(failOnce)
        self.calls: list[SimpleNamespace] = []

    def __call__(self, args, mix, runPrefix: str) -> TrainResult:
        role = Role.exploiter if runPrefix.endswith(EXPLOITER_SUFFIX) else Role.main
        generation = int(runPrefix.removesuffix(EXPLOITER_SUFFIX).rsplit("-g", 1)[1])
        side = Side(args.side)
        self.calls.append(
            SimpleNamespace(args=args, mix=mix, runPrefix=runPrefix, generation=generation, side=side, role=role)
        )
        if (generation, side, role) in self.failOnce:
            self.failOnce.discard((generation, side, role))
            raise RuntimeError("training crashed")
        run = f"{runPrefix}-{side.value}"
        path = self.root / run / "last.pt"
        path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(checkpointPath(args.init), path)
        rate = self.rate(generation, side, role) if callable(self.rate) else self.rate
        return TrainResult(
            run,
            best=path.with_name("best.pt"),
            last=path,
            bestRate=rate,
            randomRate=self.randomRate,
            passAt=0.0,
            lastRate=rate,
        )
