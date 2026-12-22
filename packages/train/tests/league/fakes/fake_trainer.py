import shutil
from collections.abc import Callable, Iterable
from pathlib import Path
from types import SimpleNamespace

from whitechapel.agents.paths import checkpointPath
from whitechapel.core.population import Population
from whitechapel.train.league.league_train_request import LeagueTrainRequest
from whitechapel.train.league.models import Role
from whitechapel.train.train_result import TrainResult


class FakeTrainer:
    """Stands in for train.train.run: the snapshot is a copy of the checkpoint
    training starts from (init), saved as <checkpoints>/<run>/last.pt (the
    request's folder, else `root`) with run = "<runPrefix>-<population>", as a
    real run is named after its prefix and population.

    `rate`: the run's last evaluation rate, a number or `rate(generation,
    population, role)`. `failOnce`: (generation, population, role) triples
    whose first run crashes. `calls` records every call (also the crashed ones):
    config, mix (the request's opponents), runPrefix, generation, population, role."""

    def __init__(
        self,
        root: Path,
        rate: float | Callable[[int, Population, Role], float] = 0.5,
        randomRate: float = 0.1,
        failOnce: Iterable[tuple[int, Population, Role]] = (),
    ):
        self.root = Path(root)
        self.rate = rate
        self.randomRate = randomRate
        self.failOnce = set(failOnce)
        self.calls: list[SimpleNamespace] = []

    def __call__(self, request: LeagueTrainRequest) -> TrainResult:
        config, generation, role = request.config, request.generation, request.role
        players = config.population
        call = SimpleNamespace(config=config, mix=request.opponents, runPrefix=request.runPrefix)
        self.calls.append(SimpleNamespace(**vars(call), generation=generation, population=players, role=role))
        if (generation, players, role) in self.failOnce:
            self.failOnce.discard((generation, players, role))
            raise RuntimeError("training crashed")
        if config.init is None:
            raise ValueError("a league run starts from a checkpoint")
        run = f"{request.runPrefix}-{players.name}"
        path = (request.checkpoints or self.root) / run / "last.pt"
        path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(checkpointPath(config.init), path)
        rate = self.rate(generation, players, role) if callable(self.rate) else self.rate
        return TrainResult(
            run,
            best=path.with_name("best.pt"),
            last=path,
            bestRate=rate,
            randomRate=self.randomRate,
            passAt=0.0,
            lastRate=rate,
        )
