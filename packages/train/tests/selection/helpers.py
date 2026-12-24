"""Shared helpers of the selections' tests: a selection's config file, a fake
trainer and recorder, and a kind of selector made in the tests (LambdaSelector)."""

import argparse
from dataclasses import replace
from pathlib import Path

import numpy as np

from whitechapel.toy.toy import GAME, GAME_OPTION
from whitechapel.train.evaluation import Evaluation
from whitechapel.train.imitation.demonstrations import Demonstrations
from whitechapel.train.objective import Objective
from whitechapel.train.ppo_config import PPOConfig
from whitechapel.train.selection.__main__ import parseArgs, selectorOf
from whitechapel.train.selection.selector import Selector
from whitechapel.train.selection.selector_registry import SELECTORS
from whitechapel.train.side_options import sideOptionsOf
from whitechapel.train.train_config import TrainConfig
from whitechapel.train.train_result import TrainResult
from whitechapel.train.win_record import WinRecord

# the run every candidate shares: the runner against the greedy chaser, short
SHARED = (
    'side = "runner"\nopponent = "greedy"\neval-opponents = ["greedy", "random"]\neval-games = 40\nenvs = 1\n'
    "[runner.ppo]\nbudget = 2000\neval-every = 1000\n[runner.rewards]\ngamma = 0.9\n"
)
SHAPERS = 'selector = "shaper"\nname = "runner-shapers"\nvalues = ["none", "home"]\nbaseline = "none"\n' + SHARED
NETWORKS = (
    'selector = "network"\nname = "runner-networks"\nbaseline = "gnn1x8"\n'
    'values = [{net = "gnn", layers = 1, hidden = 8}, {net = "gnn", layers = 2, hidden = 8}]\n'
    + SHARED
    + '[runner.imitate]\nteacher = "greedy"\n'
)
LAMBDAS = 'selector = "gae-lambda"\nname = "lambdas"\nvalues = [0.9, 0.95, 0.97, 0.99]\nbaseline = "lambda-0.9"\n'


@SELECTORS.register("gae-lambda")
class LambdaSelector(Selector):
    """A kind of selector made in the tests, the base unchanged: it varies
    `[<side>.ppo] gae-lambda`, its values numbers labelled lambda-<value>."""

    def variedKey(self) -> str:
        return f"[{self.shared.side.value}.ppo] gae-lambda"

    def isVariedSet(self, args: argparse.Namespace) -> bool:
        return sideOptionsOf(PPOConfig, args, self.shared.side).gaeLambda != PPOConfig().gaeLambda

    def valueOf(self, args: argparse.Namespace, text: str) -> float:
        return float(text)

    def labelOf(self, value: float) -> str:
        return f"lambda-{value:g}"

    def runWith(self, args: argparse.Namespace, value: float) -> TrainConfig:
        return replace(self.shared, ppo=replace(self.shared.ppo, gaeLambda=value))


def configFile(tmp_path: Path, text: str) -> Path:
    tmp_path.mkdir(parents=True, exist_ok=True)
    path = tmp_path / "selection.toml"
    path.write_text(text)
    return path


def argsOf(tmp_path: Path, text: str, *flags: str) -> argparse.Namespace:
    return parseArgs(GAME, [*GAME_OPTION, "--config", str(configFile(tmp_path, text)), *flags])


def loaded(tmp_path: Path, text: str, *flags: str, **workers) -> Selector:
    """The selection the config text describes (and the flags typed after it), its folder under tmp_path."""
    return selectorOf(GAME, argsOf(tmp_path, text, *flags), root=tmp_path, **workers)


def evaluations(*wins: int, games: int = 100) -> tuple[Evaluation, ...]:
    """One evaluation per value, 1,000 decisions apart, `wins` of `games` against one opponent."""
    return tuple(Evaluation(1_000 * k, {"greedy": WinRecord(w, games)}) for k, w in enumerate(wins))


class FakeTrainer:
    """Records each run's request and returns it done: a ppo run with two
    evaluations (40 then 50 wins of 100), an imitation with its teacher's rate
    and agreement. `failAfter` runs, the machine goes down."""

    def __init__(self, failAfter: int | None = None):
        self.failAfter, self.calls = failAfter, []

    def __call__(self, request):
        if self.failAfter is not None and len(self.calls) >= self.failAfter:
            raise RuntimeError("the machine went down")
        self.calls.append(request)
        last = request.checkpoints / request.config.runLabel / "last.pt"
        if request.config.objective == Objective.imitate:
            return TrainResult(request.config.runLabel, last, last, 0.4, 0.1, 0.4, seconds=60.0, teacherRate=0.5)
        return TrainResult(
            request.config.runLabel, last, last, 0.5, 0.1, 0.5, evaluations(40, 50), 60.0, "budget spent"
        )

    def runs(self, objective: Objective) -> list[TrainConfig]:
        """The configs of the runs of this objective, in their order."""
        return [request.config for request in self.calls if request.config.objective == objective]


class FakeRecorder:
    """Stands in for the teacher's recording (imitate.record): counts the tasks it records."""

    def __init__(self):
        self.tasks = []

    def __call__(self, game, task) -> Demonstrations:
        self.tasks.append(task)
        return Demonstrations({}, np.zeros(0), np.zeros(0), np.zeros(0, dtype=bool))
