import logging
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from torch import nn
from torch.utils.tensorboard import SummaryWriter

from whitechapel.agents.checkpoint import Checkpoint
from whitechapel.agents.networks import NetworkSpec
from whitechapel.core.metrics import rateKey
from whitechapel.train import paths
from whitechapel.train.evaluation_log import EvaluationLog
from whitechapel.train.train_request import TrainRequest

log = logging.getLogger(__name__)

BEST, LAST = "best.pt", "last.pt"  # a run's checkpoints: its best evaluation's network, and its last
# in a run's folder: a checkpoint per evaluation (<decisions>.pt), and each evaluation's games traced
EVALUATIONS, TRACES = "evaluations", "traces"


@dataclass(frozen=True)
class RunOutputs:
    """Where a training run writes, whatever its objective: its name, its
    checkpoints' folder (<checkpoints>/<run>/) and its TensorBoard writer
    (training/logs/tb/<run>/). A PPO run's folder also holds a checkpoint of
    each evaluation's network (evaluations/<decisions>.pt) and, with its
    telemetry on, each evaluation's traced games
    (traces/eval-<decisions>.games.parquet and .decisions.parquet)."""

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

    def evaluations(self, baseline: float) -> EvaluationLog:
        """The log of the run's evaluations, each eval opponent's apart, read
        against `baseline`: a random learner's rate against the same opponents,
        recorded too (eval/random_<metric>_rate)."""
        config = self.request.config
        self.writer.add_scalar(f"eval/random_{rateKey(config.metric)}", baseline, 0)
        labels = [opponent.label for opponent in config.evaluated]
        return EvaluationLog(self.writer, config.side, config.metric, baseline, labels)

    def evaluationCheckpoint(self, decisions: int) -> Path:
        """The checkpoint of the network the evaluation after `decisions` decisions played."""
        return self.folder / EVALUATIONS / f"{decisions}.pt"

    @staticmethod
    def traceName(decisions: int) -> str:
        """The name of the trace of the evaluation after `decisions` decisions."""
        return f"eval-{decisions}"

    def evaluationTrace(self, decisions: int) -> Path:
        """Where that evaluation's trace goes: its two files' base (telemetry/trace_files.py)."""
        return self.folder / TRACES / self.traceName(decisions)

    def recordStop(self, reason: str) -> None:
        """Why the run ended, in TensorBoard and the console."""
        self.writer.add_text("stopped", reason)
        log.info(f"run {self.runId} ended: {reason}")

    def save(self, fileName: str, networks: tuple[nn.Module, nn.Module], evaluation: EvaluationLog, **meta: Any):
        """The actor and critic as a checkpoint, with the run's record (and `meta`) in its meta;
        `fileName` is in the run's folder, or in a folder of it (evaluations/<decisions>.pt)."""
        config = self.request.config
        record = {
            "run": self.runId,
            "decisions": evaluation.decisions,
            rateKey(config.metric): evaluation.lastRate,
            "metric": config.metric,
            "opponent": config.against,
            "init": config.start,
            "config": config.record(),
        }
        actor, critic = networks
        Checkpoint.of(config.side, self.network, actor, critic, record | meta).save(self.folder / fileName)
