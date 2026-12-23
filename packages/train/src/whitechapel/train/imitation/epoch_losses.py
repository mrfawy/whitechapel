from dataclasses import dataclass, field


@dataclass(frozen=True)
class EpochLosses:
    """One epoch of an imitation (imitation/student.py): the mean move and value
    losses, and, for a student with auxiliary heads, how sure each head is of
    its truth, as "one of N" (doc/auxiliary-heads.md), by the target's name."""

    move: float
    value: float
    auxiliary: dict[str, float] = field(default_factory=dict)

    def line(self) -> str:
        heads = "".join(f", {name} one of {n:.1f}" for name, n in self.auxiliary.items())
        return f"move loss {self.move:.3f}, value loss {self.value:.3f}{heads}"
