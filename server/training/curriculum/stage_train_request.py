from dataclasses import dataclass

from training.curriculum.stage import Stage
from training.train_request import TrainRequest


@dataclass(frozen=True, kw_only=True)
class StageTrainRequest(TrainRequest):
    """A curriculum's training run, and the stage it trains."""

    stage: Stage
