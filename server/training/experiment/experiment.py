import logging
import time
from pathlib import Path

from rl.checkpoint import Checkpoint
from rl.episode import Episode
from rl.networks import NetworkSpec
from rl.policies import make
from rl.side import Side
from training import paths, train
from training.curriculum.stages import WARM_UP
from training.experiment.copy_record import CopyRecord
from training.experiment.experiment_config import ExperimentConfig
from training.experiment.experiment_report import experimentReport
from training.experiment.run_record import RunRecord
from training.imitation import imitate
from training.imitation.imitator import Imitator
from training.imports import importsBySide
from training.league.match_job import MatchJob
from training.league.match_player import MatchPlayer
from training.league.matches import playJobs
from training.ppo_config import PPOConfig
from training.train_config import TrainConfig
from training.train_request import TrainRequest
from training.trainer import Trainer

log = logging.getLogger(__name__)

YARDSTICK_SEED = 80_000_000  # the yardstick matches' games: the same for every run of every experiment


class Experiment:
    """Runs an ExperimentConfig in its folder (training/experiments/<name>/):
    every network's copy first (the screen), then the runs seed by seed, so a
    first look at every network comes before the repeats. The imitator, the
    trainer and the match player are injected (tests pass fakes)."""

    def __init__(
        self,
        config: ExperimentConfig,
        imitator: Imitator = imitate.run,
        trainer: Trainer[TrainRequest] = train.run,
        matches: MatchPlayer = playJobs,
        root: Path | None = None,
    ):
        self.config = config
        self.imitator, self.trainer, self.matches = imitator, trainer, matches
        self.folder = (paths.EXPERIMENTS if root is None else Path(root)) / config.name

    def copyPath(self, network: NetworkSpec) -> Path:
        return self.folder / "copies" / f"{network.name}.pt"

    def recordPath(self, network: NetworkSpec, seed: int) -> Path:
        return self.folder / "records" / f"{network.name}-s{seed}.json"

    def run(self) -> None:
        copies = {network.name: self.copy(network) for network in self.config.networks}
        for seed in self.config.seeds:
            for network in self.config.networks:
                if self.recordPath(network, seed).exists():
                    continue
                if not copies[network.name].passed:
                    log.info(f"{network.name}: its copy failed the warm-up's check, so it has no runs")
                    continue
                self.train(network, seed)
                self.writeReport()
        log.info(self.writeReport())

    def copy(self, network: NetworkSpec) -> CopyRecord:
        """The network's warm-up copy of the side's import (or its bot), made once."""
        out, side = self.copyPath(network), self.config.side
        record = out.with_suffix(".json")
        if record.exists():
            return CopyRecord.load(record)
        stage = WARM_UP[side].withImports(side, importsBySide(list(self.config.imports)))
        log.info(f"{network.name}: the warm-up copy")
        started = time.time()
        result = self.imitator(stage, side, network, 0, out)
        checkpoint = Checkpoint.load(out)
        weights = sum(t.numel() for t in [*checkpoint.actor.values(), *checkpoint.critic.values()])
        copied = CopyRecord(
            network.name,
            weights,
            result.rate,
            result.teacherRate,
            result.agreement,
            result.passed,
            (time.time() - started) / 60,
        )
        copied.save(record)
        return copied

    def train(self, network: NetworkSpec, seed: int) -> RunRecord:
        """A run from the network's copy, then its last checkpoint against the yardsticks."""
        config, side = self.config, self.config.side
        log.info(f"{network.name}, seed {seed}: the training run")
        started = time.time()
        result = self.trainer(
            TrainRequest(
                config=TrainConfig(
                    side=side,
                    opponentLabel=config.opponent,
                    episode=Episode.game,
                    fullBudget=True,
                    decisions=config.decisions,
                    epoch=config.epoch,
                    envs=config.envs,
                    evalEpisodes=config.evalEpisodes,
                    seed=seed,
                    init=str(self.copyPath(network)),
                    ppo=PPOConfig(learningRate=config.learningRate),
                ),
                opponent=make(side.opponent, config.opponent),
                runPrefix=f"{config.name}-{network.name}-s{seed}",
                checkpoints=self.folder / "runs",
            )
        )
        trained = time.time()
        rates = self.measure(str(result.last))
        record = RunRecord(
            network.name,
            seed,
            result.run,
            result.curve,
            rates,
            (trained - started) / 60,
            (time.time() - trained) / 60,
        )
        record.save(self.recordPath(network, seed))
        return record

    def measure(self, checkpoint: str) -> dict[str, float]:
        """The checkpoint's win rate against each yardstick, on the same games for every run."""
        config, side = self.config, self.config.side
        jobs = {}
        for i, yardstick in enumerate(config.yardsticks):
            jack, police = (checkpoint, yardstick) if side == Side.jack else (yardstick, checkpoint)
            jobs[yardstick] = MatchJob(jack, police, config.yardstickGames, YARDSTICK_SEED + 10_000 * i)
        byJob = {job: yardstick for yardstick, job in jobs.items()}
        rates = {}
        for job, result in self.matches(list(jobs.values()), config.envs):
            rates[byJob[job]] = result.jackScore if side == Side.jack else 1 - result.jackScore
        return {yardstick: rates[yardstick] for yardstick in config.yardsticks}

    def records(self) -> tuple[list[CopyRecord], list[RunRecord]]:
        copies = [CopyRecord.load(p) for p in sorted((self.folder / "copies").glob("*.json"))]
        runs = [RunRecord.load(p) for p in sorted((self.folder / "records").glob("*.json"))]
        return copies, runs

    def writeReport(self) -> str:
        """The comparison table, also saved as report.txt."""
        report = experimentReport(self.config, *self.records())
        self.folder.mkdir(parents=True, exist_ok=True)
        (self.folder / "report.txt").write_text(report + "\n")
        return report
