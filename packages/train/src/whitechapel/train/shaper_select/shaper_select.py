import json
import logging
from dataclasses import replace
from pathlib import Path

from whitechapel.core.game import Game
from whitechapel.train import parallel_runs, paths, train
from whitechapel.train.run_job import RunJob
from whitechapel.train.shaper_select.candidate_result import CandidateResult
from whitechapel.train.shaper_select.learning_curves import curvesFigure
from whitechapel.train.shaper_select.shaper_select_config import ShaperSelectConfig
from whitechapel.train.shaper_select.shaper_select_report import shaperSelectReport
from whitechapel.train.train_request import TrainRequest
from whitechapel.train.trainer import Trainer

log = logging.getLogger(__name__)


class ShaperSelect:
    """Runs a ShaperSelectConfig in its folder (training/shaper_selections/<name>/):
    one trainer run per shaper (train.run: the selection's run config with the
    shaper's rewards), `parallel` at a time, each recorded as it ends
    (candidates/<shaper>.json, its checkpoints under runs/), so a stopped
    selection resumes with the candidates not done; then its report
    (report.txt) and learning curves (curves.png).

    Every candidate's run has the same seed, so they play the same games until
    their shaping sets them apart; the seed is kept in the folder with the
    shapers when the selection starts (selection.json), so a resumed one plays
    the games it started with (a run config without a seed draws a fresh one
    each time it loads), and other shapers need a new name. The trainer is
    injected (tests pass fakes)."""

    def __init__(
        self,
        config: ShaperSelectConfig,
        game: Game,
        trainer: Trainer[TrainRequest] = train.run,
        root: Path | None = None,
    ):
        if config.run.side not in game.sides:
            raise ValueError(f"shaper selection {config.name} trains {config.run.side.value}, no side of {game.name}")
        self.config, self.game, self.trainer = config, game, trainer
        self.folder = (paths.SHAPER_SELECTIONS if root is None else Path(root)) / config.name

    def resultPath(self, shaper: str) -> Path:
        return self.folder / "candidates" / f"{shaper}.json"

    def run(self) -> str:
        """Every candidate not run yet, run; returns the report."""
        seed = self.keptSeed()
        todo = [shaper for shaper in self.config.shapers if not self.resultPath(shaper).exists()]
        jobs = [RunJob(replace(self.config.runOf(shaper), seed=seed), self.folder / "runs") for shaper in todo]
        shapers = {job.config.runLabel: shaper for job, shaper in zip(jobs, todo, strict=True)}
        log.info(f"shaper selection {self.config.name}: {len(jobs)} candidates to run, seed {seed}")
        for job, result in parallel_runs.trainJobs(self.game, jobs, self.config.parallel, self.trainer):
            shaper = shapers[job.config.runLabel]
            CandidateResult.of(shaper, result).save(self.resultPath(shaper))
            log.info(f"shaper selection {self.config.name}: {shaper} done, {result.lastRate:.0%} at its end")
        return self.writeReport()

    def keptSeed(self) -> int:
        """The seed of every candidate's run: the run config's when the selection
        starts, kept with its shapers; a resumed selection with other shapers is refused."""
        path = self.folder / "selection.json"
        if not path.exists():
            self.folder.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps({"shapers": list(self.config.shapers), "seed": self.config.run.seed}) + "\n")
            return self.config.run.seed
        kept = json.loads(path.read_text())
        if kept["shapers"] != list(self.config.shapers):
            raise ValueError(
                f"shaper selection {self.config.name} tries {', '.join(kept['shapers'])} ({path}): "
                "other shapers need a new name"
            )
        return kept["seed"]

    def results(self) -> dict[str, CandidateResult]:
        """The candidates run so far, by shaper."""
        records = {shaper: self.resultPath(shaper) for shaper in self.config.shapers}
        return {shaper: CandidateResult.load(path) for shaper, path in records.items() if path.exists()}

    def writeReport(self) -> str:
        """The report so far, saved as report.txt, and the learning curves so far as curves.png."""
        results = self.results()
        report = shaperSelectReport(self.config, results)
        self.folder.mkdir(parents=True, exist_ok=True)
        (self.folder / "report.txt").write_text(report + "\n")
        if results:
            curvesFigure(self.config, results).savefig(self.folder / "curves.png", dpi=100)
        return report
