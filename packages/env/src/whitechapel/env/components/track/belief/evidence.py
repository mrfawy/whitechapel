from dataclasses import dataclass

from whitechapel.env.components.track.belief.evidence_kind import EvidenceKind


@dataclass(frozen=True)
class Evidence:
    """A search or arrest result at a spot (by spot idx)."""

    kind: EvidenceKind
    spot: int
