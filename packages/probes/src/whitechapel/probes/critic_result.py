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
    values' and returns' means. With the probe's `fresh`: how many positions
    the held-out half of the games has (`heldOut`, 0 without it), the share a
    fresh critic trained on the other half explains there (`freshExplained`),
    and the run's critic's share on the same half (`runExplainedHeldOut`)."""

    side: str
    learner: str
    gamma: float
    positions: int
    explained: float | None
    meanValue: float
    meanReturn: float
    heldOut: int
    freshExplained: float | None
    runExplainedHeldOut: float | None

    def numbers(self) -> dict[str, float]:
        shares = {"explained": self.explained, "freshExplained": self.freshExplained}
        shares["runExplainedHeldOut"] = self.runExplainedHeldOut
        known = {name: share for name, share in shares.items() if share is not None}
        return {"positions": self.positions, **known, "meanValue": self.meanValue, "meanReturn": self.meanReturn}

    def text(self) -> str:
        explained = "nothing (its returns don't vary)" if self.explained is None else f"{self.explained:.1%}"
        return (
            f"At {self.side}'s {count(self.positions)} positions, {shortSpec(self.learner)}'s critic explains "
            f"{explained} of its returns (gamma {self.gamma}): its values average {self.meanValue:+.3f}, "
            f"the returns {self.meanReturn:+.3f}.{self._fresh()}"
        )

    def _fresh(self) -> str:
        """The fresh critic's comparison, if one was trained."""
        if not self.heldOut:
            return ""
        return (
            f" On the {count(self.heldOut)} positions of the held-out half of the games, a fresh critic trained "
            f"on the other half explains {_share(self.freshExplained)}, the run's {_share(self.runExplainedHeldOut)}."
        )


def _share(share: float | None) -> str:
    return "nothing (the returns don't vary)" if share is None else f"{share:.1%}"
