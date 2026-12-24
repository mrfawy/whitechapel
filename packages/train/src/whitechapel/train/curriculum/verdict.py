"""A warm-up copy's verdict (doc/training-manual.md, section 4): it passes once
it wins PASS_SHARE of what its teacher wins on the same evaluation games."""

from whitechapel.train.train_result import TrainResult

PASS_SHARE = 0.8


def copyPassed(result: TrainResult) -> bool:
    """Whether an imitate run's network wins its share of its teacher's rate."""
    return result.teacherRate is not None and result.lastRate >= PASS_SHARE * result.teacherRate
