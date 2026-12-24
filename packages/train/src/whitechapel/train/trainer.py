from typing import Protocol, TypeVar

from whitechapel.train.train_request import TrainRequest
from whitechapel.train.train_result import TrainResult

RequestT = TypeVar("RequestT", bound=TrainRequest, contravariant=True)


class Trainer(Protocol[RequestT]):
    """What trains a network for every selector (the league and its warm-up, the
    network and shaper selectors, showdown): train.train.run, or a stand-in in
    tests. Each hands it its own kind of TrainRequest, which may also say what
    the run is for (a league's generation and role)."""

    def __call__(self, request: RequestT, /) -> TrainResult: ...
