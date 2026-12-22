from dataclasses import dataclass

from whitechapel.research.contracts.answer import Answer
from whitechapel.research.contracts.diagnosis import Diagnosis
from whitechapel.research.contracts.gate_result import GateResult
from whitechapel.research.contracts.ledger_line import LedgerLine
from whitechapel.research.contracts.unit import Unit
from whitechapel.research.contracts.verdict import Verdict


@dataclass(frozen=True)
class Briefing:
    """What the crew decides from: the unit just trained, its verdicts and
    diagnosis, the ledger, the human's answers, and the gate's reason when it
    is deciding again after a rejection (None otherwise)."""

    unit: Unit
    verdicts: tuple[Verdict, ...]
    diagnosis: Diagnosis
    ledger: tuple[LedgerLine, ...]
    answers: tuple[Answer, ...]
    rejected: GateResult | None
