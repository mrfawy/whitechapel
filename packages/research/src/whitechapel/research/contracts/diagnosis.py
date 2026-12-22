from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Diagnosis:
    """Why a population is or isn't improving, in plain lines, and the report
    they come from (None: no runs to diagnose, as after a warm-up round)."""

    findings: tuple[str, ...]
    report: Path | None
