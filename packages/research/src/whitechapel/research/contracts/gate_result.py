from dataclasses import dataclass


@dataclass(frozen=True)
class GateResult:
    """Whether a change passes the gate, and the rule it broke if not (empty when accepted)."""

    commit: str
    accepted: bool
    reason: str
