from pathlib import Path
from types import SimpleNamespace

from training.curriculum.stage_train_request import StageTrainRequest
from training.train_result import TrainResult


class StageTrainer:
    """Stands in for training.train.run in curriculum tests: writes a best and a
    last "checkpoint" (text files naming the stage and which one it is) and
    passes the stages listed in `passes`. `calls` records every call."""

    def __init__(self, root: Path, passes: dict[str, bool]):
        self.root = Path(root)
        self.passes = passes
        self.calls: list[SimpleNamespace] = []

    def __call__(self, request: StageTrainRequest) -> TrainResult:
        stage = request.stage.name
        self.calls.append(
            SimpleNamespace(config=request.config, opponent=request.opponent, runPrefix=request.runPrefix, stage=stage)
        )
        run = self.root / request.runPrefix
        run.mkdir(parents=True, exist_ok=True)
        (run / "best.pt").write_text(f"{stage} best")
        (run / "last.pt").write_text(f"{stage} last")
        passed = self.passes.get(stage, False)
        return TrainResult(
            request.runPrefix,
            run / "best.pt",
            run / "last.pt",
            bestRate=0.9 if passed else 0.1,
            randomRate=0.0,
            passAt=0.5,
            lastRate=0.1,
        )
