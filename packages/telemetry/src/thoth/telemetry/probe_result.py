import json
from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass
from typing import Any, Self


@dataclass(frozen=True)
class ProbeResult(ABC):
    """What a probe answered about one trace (doc/telemetry.md, "Probes"): the
    parent of every probe's result, which adds the fields its answer needs.

    probe: the probe's name (`PROBES`, which finds the class that reads the
    result back); settings: its settings, as plain values; trace, game and
    gameVersion: the trace it measured, of which game at which version
    (`Game.version`). Saved as JSON beside the trace (telemetry/result_files.py)."""

    probe: str
    settings: dict[str, Any]
    trace: str
    game: str
    gameVersion: int

    @abstractmethod
    def numbers(self) -> dict[str, float]:
        """The headline numbers, by name: what any reader can list or plot
        without knowing the probe (the `probe` command's columns over a folder)."""

    @abstractmethod
    def text(self) -> str:
        """The answer in a few sentences."""

    def toJson(self) -> str:
        """Every field as JSON, the probe's name among them."""
        return json.dumps(asdict(self), indent=2)

    @classmethod
    def fromPlain(cls, values: dict[str, Any]) -> Self:
        """The result `toJson` wrote, read back; ValueError for fields that aren't this class's."""
        try:
            return cls(**values)
        except TypeError as e:  # a field missing or unknown: another probe's result, or another version of it
            raise ValueError(f"not a {cls.__name__}: {e}") from e
