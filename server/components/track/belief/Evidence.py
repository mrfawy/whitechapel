from dataclasses import dataclass

from components.track.belief.EvidenceKind import EvidenceKind


@dataclass(frozen=True)
class Evidence:
    """A search or arrest result at a spot (by spot idx)."""

    kind: EvidenceKind
    spot: int
