import logging
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path

from torch.utils.tensorboard import SummaryWriter

from whitechapel.agents.checkpoint import Checkpoint
from whitechapel.agents.networks import NetworkSpec
from whitechapel.core.metrics import rateKey
from whitechapel.train import paths
from whitechapel.train.evaluation_tracker import EvaluationTracker
from whitechapel.train.learner import Learner
from whitechapel.train.pass_bar import PassBar
from whitechapel.train.train_request import TrainRequest

log = logging.getLogger(__name__)

BEST, LAST = "best.pt", "last.pt"  # a run's checkpoints: its best evaluation's network, and its last


@dataclass(frozen=True)
class RunOutputs:
    """Where a training run writes: its name, its checkpoints' folder
    (<checkpoints>/<run>/) and its TensorBoard writer (training/logs/tb/<run>/)."""

    runId: str
    folder: Path
    writer: SummaryWriter
    request: TrainRequest
    network: NetworkSpec

    @classmethod
    def open(cls, resources: ExitStack, request: TrainRequest, network: NetworkSpec, runId: str) -> "RunOutputs":
        """The run's outputs, its writer closed with `resources`."""
        folder = (request.checkpoints or paths.CHECKPOINTS) / runId
        writer = SummaryWriter(str(paths.TB_LOGS / runId))
        resources.callback(writer.close)
        writer.add_text("config", str(request.config.record()))
        log.info(f"run {runId}: TensorBoard (make tensorboard) and {folder}")
        return cls(runId, folder, writer, request, network)

    def recordBaseline(self, bar: PassBar) -> None:
        self.writer.add_scalar(f"eval/random_{rateKey(bar.metric)}", bar.baseline, 0)

    def save(self, fileName: str, learner: Learner, evaluation: EvaluationTracker | None) -> None:
        """The learner's networks as a checkpoint, with the run's record in its
        meta: its last evaluation's decisions and rate (a run without
        evaluations: its budget, and no rate)."""
        config = self.request.config
        meta = {
            "run": self.runId,
            "decisions": evaluation.decisions if evaluation is not None else config.decisions,
            "metric": config.metric,
            "opponent": config.opponentLabel,
            "init": config.init,
            "config": config.record(),
        }
        if evaluation is not None:
            meta[rateKey(config.metric)] = evaluation.lastRate
        Checkpoint.of(config.population, self.network, learner.actor, learner.critic, meta).save(self.folder / fileName)
