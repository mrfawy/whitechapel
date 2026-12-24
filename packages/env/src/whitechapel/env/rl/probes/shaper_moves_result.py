from dataclasses import dataclass

from whitechapel.telemetry.probe_result import ProbeResult
from whitechapel.telemetry.text_table import count


@dataclass(frozen=True)
class ShaperMovesResult(ProbeResult):
    """The `shaper-moves` probe's answer: for each registered shaper, by
    "<side>:<name>", the decisions of its side measured (each with one of the
    side's before it that night), its potential's mean |change| per decision,
    and the share of decisions where it moved (env/rl/probes/shaper_tally.py)."""

    shapers: dict[str, dict[str, float]]

    def numbers(self) -> dict[str, float]:
        """Each shaper's mean move, as "<side>:<name>", and its moving share, as "<side>:<name>:moving"."""
        numbers: dict[str, float] = {}
        for key, moves in self.shapers.items():
            numbers |= {key: moves["meanMove"], f"{key}:moving": moves["movingShare"]}
        return numbers

    def text(self) -> str:
        shapers = "; ".join(
            f"{key} {moves['meanMove']:.4f} a decision, moving at {moves['movingShare']:.0%} "
            f"of {count(int(moves['decisions']))}"
            for key, moves in self.shapers.items()
        )
        return f"How much each shaper's potential moves between its side's decisions: {shapers}."
