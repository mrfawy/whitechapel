from collections.abc import Callable
from dataclasses import dataclass

from whitechapel.research.applier.applier import Applier
from whitechapel.research.crew.crew import Crew
from whitechapel.research.diagnostician.diagnostician import Diagnostician
from whitechapel.research.evaluator.evaluator import Evaluator
from whitechapel.research.gate.gate import Gate
from whitechapel.research.reporter.reporter import Reporter
from whitechapel.research.trainer.trainer import Trainer


@dataclass(frozen=True)
class Components:
    """What fills each role for the orchestrator: switchable one by one (a crew of
    agents for one, a cluster for one machine) without the others noticing.
    `head` is the research branch's latest commit, where a unit without a change
    runs; `wait` sleeps between looks at a running unit (tests pass one that doesn't)."""

    trainer: Trainer
    evaluator: Evaluator
    diagnostician: Diagnostician
    crew: Crew
    gate: Gate
    applier: Applier
    reporter: Reporter
    head: Callable[[], str]
    wait: Callable[[float], None]
