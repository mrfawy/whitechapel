from dataclasses import dataclass


@dataclass(frozen=True)
class Change:
    """What a decision changes: one commit on the research branch, the
    hypothesis it tests, what would show it worked, and after how many units it
    is kept or reverted."""

    commit: str
    hypothesis: str
    expects: str
    judgedAfter: int
