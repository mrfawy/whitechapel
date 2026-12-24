from dataclasses import dataclass

from whitechapel.telemetry.probe_result import ProbeResult


@dataclass(frozen=True)
class GamesResult(ProbeResult):
    """The tests' Games probe's answer: how many games the trace holds."""

    games: int

    def numbers(self) -> dict[str, float]:
        return {"games": self.games}

    def text(self) -> str:
        return f"{self.games} games"
