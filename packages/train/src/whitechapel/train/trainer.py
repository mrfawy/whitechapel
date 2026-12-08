from typing import Protocol, TypeVar

from whitechapel.train.train_request import TrainRequest
from whitechapel.train.train_result import TrainResult

RequestT = TypeVar("RequestT", bound=TrainRequest, contravariant=True)


class Trainer(Protocol[RequestT]):
    """What trains a network for the curriculum and the league: train.train.run,
    or a stand-in in tests. Each hands it its own kind of TrainRequest, which
    also says what the run is for (a stage; a generation and role)."""

    def __call__(self, request: RequestT, /) -> TrainResult: ...
