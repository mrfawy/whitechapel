import shutil
from pathlib import Path
from types import SimpleNamespace
from typing import Iterable, List, Tuple

from rl.policies import checkpointPath
from rl.side import Side
from training.train_result import TrainResult


class FakeTrainer:
    """Stands in for training.train.run: the best response is a copy of the
    checkpoint training starts from (--init), saved as <root>/<run>/last.pt with
    run = "<runPrefix>-<side>", as a real run is named after its prefix and side.

    `failOnce`: (generation, side) pairs whose first run crashes. `calls` records
    every call (also the crashed ones): args, mix, runPrefix, generation, side."""

    def __init__(self, root: Path, rate: float = 0.5, randomRate: float = 0.1,
                 failOnce: Iterable[Tuple[int, Side]] = ()):
        self.root = Path(root)
        self.rate = rate
        self.randomRate = randomRate
        self.failOnce = set(failOnce)
        self.calls: List[SimpleNamespace] = []

    def __call__(self, args, mix, runPrefix: str) -> TrainResult:
        generation = int(runPrefix.rsplit("-g", 1)[1])
        side = Side(args.side)
        self.calls.append(SimpleNamespace(args=args, mix=mix, runPrefix=runPrefix, generation=generation, side=side))
        if (generation, side) in self.failOnce:
            self.failOnce.discard((generation, side))
            raise RuntimeError("training crashed")
        run = f"{runPrefix}-{side.value}"
        path = self.root / run / "last.pt"
        path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(checkpointPath(args.init), path)
        return TrainResult(run, best=path.with_name("best.pt"), last=path, bestRate=self.rate,
                           randomRate=self.randomRate, passAt=0.0, lastRate=self.rate)
