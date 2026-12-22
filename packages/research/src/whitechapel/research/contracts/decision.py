from dataclasses import dataclass

from whitechapel.research.contracts.change import Change
from whitechapel.research.contracts.custom_probe import CustomProbe
from whitechapel.research.contracts.question import Question
from whitechapel.research.contracts.settled_change import SettledChange
from whitechapel.research.contracts.trend import Trend
from whitechapel.research.contracts.unit import Unit


@dataclass(frozen=True)
class Decision:
    """The crew's step after a unit: its judgement, the next unit (None: stop
    this line), the change to train it with (None: unchanged), questions for
    the human with their defaults, the custom probes it made, and its calls on
    changes tried before (kept or discarded, and why). `default`
    marks the orchestrator's safe default, when the crew was silent or broke the contract."""

    judged: Trend
    next: Unit | None
    change: Change | None
    questions: tuple[Question, ...]
    probes: tuple[CustomProbe, ...] = ()
    settled: tuple[SettledChange, ...] = ()
    default: bool = False
