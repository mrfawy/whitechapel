import json
from pathlib import Path
from typing import Self


class JsonRecord:
    """A flat dataclass saved as one JSON file and read back (a run's record:
    its fields are the file's keys, so they never change)."""

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(vars(self), indent=1) + "\n")

    @classmethod
    def load(cls, path: Path) -> Self:
        return cls(**json.loads(path.read_text()))
