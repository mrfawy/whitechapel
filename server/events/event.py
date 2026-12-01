from dataclasses import dataclass
from typing import ClassVar


@dataclass(frozen=True)
class Event:
    """A game event; `id` (a class attribute) is the name it is emitted under."""

    id: ClassVar[str] = ""
