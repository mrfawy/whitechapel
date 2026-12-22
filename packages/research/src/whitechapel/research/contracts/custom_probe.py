from dataclasses import dataclass


@dataclass(frozen=True)
class CustomProbe:
    """A measurement the crew made for itself when no probe of the framework
    answered its question (doc/diagnostics.md, "Custom probes"): its name, its
    file on the research branch, the commit it is in, the question it answers and
    what it found. Recorded, so the framework can take in those that keep proving useful."""

    name: str
    path: str
    commit: str
    question: str
    finding: str
