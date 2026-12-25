"""How a run's evaluation is named, in its traces and its checkpoints (doc/telemetry.md): the
evaluation after <decisions> decisions is the trace eval-<decisions>, and the network it played
evaluations/<decisions>.pt in the run's folder, which the trace names as its learner's player. The
trainer writes them by these names (train/run_outputs.py), and a trace's learner is told by them
(probes/learner.py) when both its sides kept one network."""

from pathlib import Path, PurePath

EVALUATION_TRACE = "eval-"  # before the decisions, in an evaluation's trace's name
EVALUATION_NETWORKS = "evaluations"  # a run's folder of its evaluations' networks
CHECKPOINT = ".pt"


def evaluationTraceName(decisions: int) -> str:
    """The name of the trace of the evaluation after `decisions` decisions."""
    return f"{EVALUATION_TRACE}{decisions}"


def evaluationNetwork(folder: Path, decisions: int) -> Path:
    """The checkpoint of the network that evaluation played, in the run's folder."""
    return folder / EVALUATION_NETWORKS / f"{decisions}{CHECKPOINT}"


def playedEvaluation(spec: str, trace: str) -> bool:
    """Whether a player's spec is the network of the evaluation the trace named `trace` is."""
    path = PurePath(spec)
    decisions = trace.removeprefix(EVALUATION_TRACE)
    return (
        trace.startswith(EVALUATION_TRACE)
        and path.parent.name == EVALUATION_NETWORKS
        and path.name == f"{decisions}{CHECKPOINT}"
    )
