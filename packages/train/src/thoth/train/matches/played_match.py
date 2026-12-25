from dataclasses import dataclass

from thoth.telemetry.trace import Trace
from thoth.train.tally import Tally


@dataclass(frozen=True)
class PlayedMatch:
    """A match played (matches.playJob): its games counted, and, for a traced
    job, their rows (a trace of its games, numbered from 0, whose players are
    the job's specs, checkpoints relative to the root); None for a job that
    isn't traced."""

    tally: Tally
    trace: Trace | None = None
