from dataclasses import dataclass

from whitechapel.telemetry.probe_result import ProbeResult
from whitechapel.telemetry.text_table import count


@dataclass(frozen=True)
class KindsResult(ProbeResult):
    """The `kinds` probe's answer: over `games` games, each side's decisions of
    each kind per game, by the side's name and the kind's (`Game.actionKind`)."""

    games: int
    kinds: dict[str, dict[str, float]]

    def numbers(self) -> dict[str, float]:
        """Each side's decisions of each kind per game, as "<side>:<kind>"."""
        numbers: dict[str, float] = {}
        for side, kinds in self.kinds.items():
            numbers |= {f"{side}:{kind}": perGame for kind, perGame in kinds.items()}
        return numbers

    def text(self) -> str:
        sides = "; ".join(f"{side}: {_kinds(kinds)}" for side, kinds in self.kinds.items())
        return f"Decisions of each kind per game, over {count(self.games)} games: {sides}."


def _kinds(kinds: dict[str, float]) -> str:
    return ", ".join(f"{kind} {perGame:.1f}" for kind, perGame in kinds.items()) or "none"
