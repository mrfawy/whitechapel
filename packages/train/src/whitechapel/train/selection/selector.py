import argparse
import json
import logging
from abc import ABC, abstractmethod
from dataclasses import replace
from pathlib import Path
from typing import Any

from whitechapel.core.config_options import optionsOf
from whitechapel.core.game import Game
from whitechapel.train import parallel_runs, paths, train
from whitechapel.train.objective import Objective
from whitechapel.train.run_job import RunJob
from whitechapel.train.selection.candidate import Candidate
from whitechapel.train.selection.candidate_result import CandidateResult
from whitechapel.train.selection.learning_curves import curvesFigure
from whitechapel.train.selection.preparation_result import PreparationResult
from whitechapel.train.selection.selection_plan import SelectionPlan
from whitechapel.train.selection.selection_report import selectionReport
from whitechapel.train.selection.selector_keys import SelectorKeys
from whitechapel.train.train_config import TrainConfig
from whitechapel.train.train_request import TrainRequest
from whitechapel.train.trainer import Trainer

log = logging.getLogger(__name__)

RUNS = "runs"  # the folder of a selection's runs' checkpoints


class Selector(ABC):
    """A run config with one setting varied over values (doc/selectors.md):
    one candidate per value, the shared run with that value set; each prepared
    the same way (a kind's preparation, none by default), then trained by one
    trial run of the trainer, `parallel` at a time; each judged against the
    baseline beyond noise, and reported (report.txt, curves.png). Its folder is
    training/selections/<name>/.

    Everything is read and checked when it loads: the shared run (a run config,
    train.configOf), the selector's keys (SelectorKeys), and every candidate's
    value, label and runs. Every candidate's runs have the same seed, so they
    play the same games until their value sets them apart; the seed is kept in
    the folder with the values' labels when the selection starts
    (selection.json), so a resumed selection plays the games it started with,
    and other values need a new name. A candidate's trial and preparation are
    recorded as they end (candidates/, preparations/), and a resumed
    selection never runs a recorded one again.

    A kind of selector is a subclass registered by name (selector_registry.py)
    that says the key it varies (`variedKey`, `isVariedSet`, `runWith`), how its
    values parse and are labelled (`valueOf`, and `valuesOf` for an item that
    stands for several; `labelOf`), and, if its
    candidates are prepared, how (`preparationOf`, `preparerOf`). The trainer
    and the preparations' trainer are injected (tests pass fakes)."""

    preparationName = ""  # what a candidate's preparation is called ("warm-up"), for a kind that has one

    def __init__(
        self,
        game: Game,
        args: argparse.Namespace,
        *,
        trainer: Trainer[TrainRequest] = train.run,
        preparer: Trainer[TrainRequest] | None = None,
        root: Path | None = None,
    ):
        self.game, self.trainer = game, trainer
        self.preparer = preparer or self.preparerOf(trainer)
        self.keys = SelectorKeys(**optionsOf(SelectorKeys, args))
        self.shared = train.configOf(game, args)
        self.checkShared(args)
        self.candidates = tuple(self.candidateOf(args, value) for value in self.valuesOf(args))
        self._checkLabels()
        self.folder = (paths.SELECTIONS if root is None else Path(root)) / self.keys.name

    @abstractmethod
    def variedKey(self) -> str:
        """The key it varies, as a config names it ("[police.rewards] shaper"), for its messages and report."""

    @abstractmethod
    def isVariedSet(self, args: argparse.Namespace) -> bool:
        """Whether the shared run sets the varied key itself."""

    def valuesOf(self, args: argparse.Namespace) -> tuple[Any, ...]:
        """The values its `values` key gives, in their order: each item one value
        (`valueOf`), unless a kind reads an item as several (a range)."""
        return tuple(self.valueOf(args, text) for text in self.keys.values)

    @abstractmethod
    def valueOf(self, args: argparse.Namespace, text: str) -> Any:
        """One value, from its text in `values` (one that isn't: ValueError)."""

    @abstractmethod
    def labelOf(self, value: Any) -> str:
        """The value's label: its candidate's name in the records and the report, and in its runs' labels."""

    @abstractmethod
    def runWith(self, args: argparse.Namespace, value: Any) -> TrainConfig:
        """The shared run with the varied key set to `value`."""

    def preparationOf(self, run: TrainConfig) -> TrainConfig | None:
        """The run that prepares the candidate whose trial is `run`, its trial
        starting from the network it ends with; None (the default): none."""
        return None

    def preparerOf(self, trainer: Trainer[TrainRequest]) -> Trainer[TrainRequest]:
        """What trains the preparations when none is injected: the trials' trainer (the default)."""
        return trainer

    def checkShared(self, args: argparse.Namespace) -> None:
        """The shared run can be every candidate's: a ppo run, labelled by the
        selection, that leaves the varied key to the candidates."""
        if self.shared.objective != Objective.ppo:
            raise ValueError(f"a selection's trials are ppo runs, not {self.shared.objective.value} runs")
        if self.shared.runLabel:
            raise ValueError("a selection labels its runs by its name and their value: give no run-label")
        if self.isVariedSet(args):
            raise ValueError(
                f"a {self.keys.selector} selection sets {self.variedKey()} for each candidate: list them in values"
            )

    def candidateOf(self, args: argparse.Namespace, value: Any) -> Candidate:
        """The value's candidate: its trial's run and its preparation, labelled by the selection and the value."""
        label = self.labelOf(value)
        run = replace(self.runWith(args, value), runLabel=f"{self.keys.name}-{label}")
        preparation = self.preparationOf(run)
        if preparation is None:
            return Candidate(label, run)
        return Candidate(label, run, replace(preparation, runLabel=f"{run.runLabel}-{self.preparationName}"))

    def _checkLabels(self) -> None:
        """Each value once, and the baseline one of them."""
        labels = self.labels
        if len(set(labels)) != len(labels):
            raise ValueError(f"a selection tries each value once: {', '.join(labels)}")
        if self.keys.baseline not in labels:
            raise ValueError(f"the baseline, {self.keys.baseline!r}, is one of the values: {', '.join(labels)}")

    @property
    def labels(self) -> tuple[str, ...]:
        return tuple(candidate.label for candidate in self.candidates)

    @property
    def plan(self) -> SelectionPlan:
        """What it tries, for its report and curves."""
        return SelectionPlan(
            self.keys.selector,
            self.keys.name,
            self.variedKey(),
            self.labels,
            self.keys.baseline,
            self.shared,
            self.preparationName,
            self.candidates[0].preparation,
        )

    def resultPath(self, label: str) -> Path:
        return self.folder / "candidates" / f"{label}.json"

    def preparationPath(self, label: str) -> Path:
        return self.folder / "preparations" / f"{label}.json"

    def run(self) -> str:
        """Every candidate not run yet: its preparation (in this process, one
        after another), then its trial (`parallel` at a time); returns the report."""
        seed = self.keptSeed()
        todo = [candidate for candidate in self.candidates if not self.resultPath(candidate.label).exists()]
        log.info(f"selection {self.keys.name}: {len(todo)} candidates to run, seed {seed}")
        prepared = {candidate.label: self.prepared(candidate, seed) for candidate in todo}
        jobs = [RunJob(trialOf(candidate, prepared[candidate.label], seed), self.folder / RUNS) for candidate in todo]
        labels = {job.config.runLabel: candidate.label for job, candidate in zip(jobs, todo, strict=True)}
        for job, result in parallel_runs.trainJobs(self.game, jobs, self.keys.parallel, self.trainer):
            label = labels[job.config.runLabel]
            CandidateResult.of(label, result, prepared[label]).save(self.resultPath(label))
            log.info(f"selection {self.keys.name}: {label} done, {result.lastRate:.0%} at its end")
        return self.writeReport()

    def prepared(self, candidate: Candidate, seed: int) -> PreparationResult | None:
        """The candidate's preparation, run once with the selection's seed and recorded; None if it has none."""
        if candidate.preparation is None:
            return None
        path = self.preparationPath(candidate.label)
        if path.exists():
            return PreparationResult.load(path)
        log.info(f"selection {self.keys.name}: {candidate.label}'s {self.preparationName}")
        config = replace(candidate.preparation, seed=seed)
        record = PreparationResult.of(
            self.preparer(TrainRequest(game=self.game, config=config, checkpoints=self.folder / RUNS))
        )
        record.save(path)
        return record

    def keptSeed(self) -> int:
        """The seed of every candidate's runs: the shared run's when the
        selection starts, kept with its kind and its values' labels; a resumed
        selection of another kind or other values is refused."""
        path = self.folder / "selection.json"
        kept = {"selector": self.keys.selector, "values": list(self.labels)}
        if not path.exists():
            self.folder.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(kept | {"seed": self.shared.seed}) + "\n")
            return self.shared.seed
        saved = json.loads(path.read_text())
        if {key: saved[key] for key in kept} != kept:
            raise ValueError(
                f"selection {self.keys.name} is a {saved['selector']} selection of {', '.join(saved['values'])} "
                f"({path}): other values need a new name"
            )
        return saved["seed"]

    def results(self) -> dict[str, CandidateResult]:
        """The candidates run so far, by label."""
        records = {label: self.resultPath(label) for label in self.labels}
        return {label: CandidateResult.load(path) for label, path in records.items() if path.exists()}

    def writeReport(self) -> str:
        """The report so far, saved as report.txt, and the learning curves so far as curves.png."""
        results, plan = self.results(), self.plan
        report = selectionReport(plan, results)
        self.folder.mkdir(parents=True, exist_ok=True)
        (self.folder / "report.txt").write_text(report + "\n")
        if results:
            curvesFigure(plan, results).savefig(self.folder / "curves.png", dpi=100)
        return report


def trialOf(candidate: Candidate, preparation: PreparationResult | None, seed: int) -> TrainConfig:
    """The candidate's trial run, with the selection's seed, from its preparation's network if it has one."""
    run = replace(candidate.run, seed=seed)
    if preparation is None:
        return run
    return replace(run, network=None, start=preparation.last)
