from dataclasses import dataclass
from typing import Any

FIELDS = ("start", "growth", "cap")  # a growing value's table, in a constraints file


@dataclass(frozen=True)
class Growth:
    """A constraint's value that grows with the study's level (the
    benchmark's version: each promotion one more), written in a constraints
    file as `{ start = 500_000, growth = 1.5, cap = 2_000_000 }`: `start` at
    level 0, times `growth` for each level, never past `cap`, a whole number.
    What the study earns by raising its benchmark: longer runs, bigger leagues."""

    start: int
    growth: float
    cap: int

    def __post_init__(self):
        if self.start < 1:
            raise ValueError(f"a growing value starts at 1 at least, not {self.start}")
        if self.growth < 1:
            raise ValueError(f"a growing value's growth is 1 at least, not {self.growth}: it never shrinks")
        if self.cap < self.start:
            raise ValueError(f"a growing value's cap, {self.cap}, is below its start, {self.start}")

    @staticmethod
    def isGrowth(value: Any) -> bool:
        """Whether a constraints file's value is a growing one: a table with a `growth`."""
        return isinstance(value, dict) and "growth" in value

    @classmethod
    def of(cls, value: dict[str, Any]) -> "Growth":
        """The growing value a constraints file's table writes (another key, or one missing: ValueError)."""
        if sorted(value) != sorted(FIELDS):
            raise ValueError(f"a growing value is {{ start, growth, cap }}, not {{ {', '.join(value)} }}")
        return cls(value["start"], value["growth"], value["cap"])

    def at(self, level: int) -> int:
        """Its value at `level`."""
        return min(round(self.start * self.growth**level), self.cap)
