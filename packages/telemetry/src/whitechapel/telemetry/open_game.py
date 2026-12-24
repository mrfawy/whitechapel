from dataclasses import dataclass, field


@dataclass
class OpenGame:
    """The game a recorder is following, from its reset to its end: its seed
    and its moves so far, each with the side that played it (by its name)."""

    seed: int
    moves: list[tuple[str, int]] = field(default_factory=list)
