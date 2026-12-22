"""Stand-ins for a network selection's workers (SelectionWorkers): an imitator,
a trainer and a policy maker that do no learning, and the names its checkpoints
carry. Each test file brings its own match player, which knows its game."""

import shutil
from pathlib import Path
from types import SimpleNamespace

from whitechapel.agents.checkpoint import Checkpoint
from whitechapel.toy.fixed_policy import FixedPolicy
from whitechapel.train.imitation.imitation_result import ImitationResult
from whitechapel.train.train_result import TrainResult


class FakeImitator:
    """Saves a new network of the candidate's shape as its copy."""

    def __init__(self):
        self.calls = []

    def __call__(self, game, task, out):
        self.calls.append(
            SimpleNamespace(stage=task.stage, population=task.population, network=task.network, seed=task.seed)
        )
        Checkpoint.new(game, task.population, task.network, {}).save(out)
        return ImitationResult(rate=0.8, teacherRate=0.85, agreement=0.55, passShare=0.8)


class FakeTrainer:
    """Copies the start checkpoint as the run's last one; `failAfter` runs, it fails."""

    def __init__(self, failAfter: int | None = None):
        self.calls, self.failAfter = [], failAfter

    def __call__(self, request):
        if self.failAfter is not None and len(self.calls) >= self.failAfter:
            raise RuntimeError("the machine went down")
        self.calls.append(request)
        folder = request.checkpoints / request.runPrefix
        folder.mkdir(parents=True)
        shutil.copyfile(request.config.init, folder / "last.pt")
        return TrainResult(request.runPrefix, folder / "last.pt", folder / "last.pt", 0.5, 0.2, 0.0, 0.5, (), 120.0)


def makePolicy(seat, spec):
    return FixedPolicy(seat, 0)


def candidateId(spec: str) -> str:
    """The candidate a checkpoint is of: warm-up/player.runner-1.pt, checkpoints/player.runner-1-r2.pt."""
    return Path(spec).stem.split("-r")[0]


def trainedRounds(spec: str) -> int:
    """The round a checkpoint was trained in (0: the warm-up copy)."""
    stem = Path(spec).stem
    return int(stem.split("-r")[1]) if "-r" in stem else 0


def trainedIn(request, number: int) -> str:
    """The candidate a training request of round `number` trains (its run is <selection>-r<number>-<id>)."""
    return request.runPrefix.split(f"-r{number}-")[1]
