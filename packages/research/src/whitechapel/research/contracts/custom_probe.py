from dataclasses import dataclass


@dataclass(frozen=True)
class CustomProbe:
    """A measurement the crew made for itself when no probe of the framework
    answered its question (doc/diagnostics.md, "Custom probes"): its name, its
    file in the study's probes folder (outside git, so no reset of the research
    branch loses it), the question it answers and what it found. Recorded, so
    the framework can take in those that keep proving useful."""

    name: str
    path: str
    question: str
    finding: str
