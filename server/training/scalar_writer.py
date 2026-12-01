from typing import Protocol


class ScalarWriter(Protocol):
    """Where an EvaluationTracker writes its rates: TensorBoard's SummaryWriter,
    or a stand-in in tests."""

    def add_scalar(self, tag: str, value: float, step: int, /) -> None: ...
