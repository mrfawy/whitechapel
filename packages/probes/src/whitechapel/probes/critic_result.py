from dataclasses import dataclass

from whitechapel.telemetry.player_spec import shortSpec
from whitechapel.telemetry.probe_result import ProbeResult
from whitechapel.telemetry.text_table import count


@dataclass(frozen=True)
class CriticResult(ProbeResult):
    """The `critic` probe's answer, at the learner's positions in the trace:
    the learner's side and spec, the discount its returns are taken with
    (`gamma`, its run's), how many positions there were, the share of the
    returns' variance its critic's values explain (`explained`: 1 - Var(returns
    - values) / Var(returns); None when the returns don't vary), and the
    values' and returns' means."""

    side: str
    learner: str
    gamma: float
    positions: int
    explained: float | None
    meanValue: float
    meanReturn: float

    def numbers(self) -> dict[str, float]:
        explained = {} if self.explained is None else {"explained": self.explained}
        return {"positions": self.positions, **explained, "meanValue": self.meanValue, "meanReturn": self.meanReturn}

    def text(self) -> str:
        explained = "nothing (its returns don't vary)" if self.explained is None else f"{self.explained:.1%}"
        return (
            f"At {self.side}'s {count(self.positions)} positions, {shortSpec(self.learner)}'s critic explains "
            f"{explained} of its returns (gamma {self.gamma}): its values average {self.meanValue:+.3f}, "
            f"the returns {self.meanReturn:+.3f}."
        )
