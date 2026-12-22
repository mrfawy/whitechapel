from dataclasses import dataclass


@dataclass(frozen=True)
class LedgerLine:
    """One change on the ledger as the crew reads it: its commit, the unit it was
    decided after, its hypothesis, what it expects, after how many units it is
    judged, its status (testing, kept, discarded, crashed), whether it rests on
    a question's default, and the verdicts it was judged by."""

    commit: str
    decidedAfter: str
    hypothesis: str
    expects: str
    judgedAfter: int
    status: str
    provisional: bool
    judgement: str = ""
