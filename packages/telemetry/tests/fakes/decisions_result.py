from dataclasses import dataclass

from whitechapel.telemetry.probe_result import ProbeResult


@dataclass(frozen=True)
class DecisionsResult(ProbeResult):
    """The tests' Decisions probe's answer: each side's decisions per `per` games."""

    perGame: dict[str, float]

    def numbers(self) -> dict[str, float]:
        return dict(self.perGame)

    def text(self) -> str:
        return ", ".join(f"{side} {decisions:.1f}" for side, decisions in self.perGame.items())
