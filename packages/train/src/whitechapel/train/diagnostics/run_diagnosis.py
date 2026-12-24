from dataclasses import dataclass
from pathlib import Path

from whitechapel.probes.trace_answers import TraceAnswers
from whitechapel.train.diagnostics.training_curves import TrainingCurves


@dataclass(frozen=True)
class RunDiagnosis:
    """What a league's training run did (doc/diagnostics.md): its own record,
    early against late (TrainingCurves), and the probes' answers on its last
    evaluation's trace (`trace`, its base path; None when the run recorded no
    evaluation): how far its network moved from its start, how much of its
    returns its critic explains, its rewards by their parts, its decisions of
    each kind. The answers are kept beside the trace, as every probe's are."""

    run: str
    side: str
    role: str
    generation: int
    curves: TrainingCurves
    trace: Path | None
    answers: TraceAnswers
