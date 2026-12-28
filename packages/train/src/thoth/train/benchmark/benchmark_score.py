from dataclasses import dataclass

from thoth.train.estimate import Estimate
from thoth.train.win_record import WinRecord


@dataclass(frozen=True)
class BenchmarkScore:
    """An agent measured against a benchmark's mix: the version of the mix, its record against each member of weight, by
    the member's label in the order they joined, each member's weight, the
    bar (the rate its own population's best member gets against that mix), and the
    members it trained against (from its checkpoint's record: an overlap of
    training and ruler shows). Its mean is the games of every member
    together, each member's share of them by its weight, with the binomial
    noise of the trainer's one rule (train/estimate.py)."""

    agent: str
    side: str
    version: int
    members: dict[str, WinRecord]
    weights: dict[str, float]
    bar: float
    trainedAgainst: tuple[str, ...] = ()

    def estimate(self) -> Estimate:
        """Its win rate against the mix, with its variance: what decisions are made from."""
        return sum(self.members.values(), WinRecord(0, 0)).estimate()

    def beatsTheMix(self) -> bool:
        """Whether it beats the mix: its rate above the bar by more than its noise."""
        estimate = self.estimate()
        return estimate.value - estimate.margin > self.bar

    @property
    def worst(self) -> str:
        """The member it does worst against, by label."""
        return min(self.members, key=lambda label: self.members[label].rate)

    def line(self) -> str:
        """Its rate against the mix with its noise and the bar, whether it beats
        it, its worst member, each member's rate and weight, what it trained
        against, and the version of its mix."""
        members = ", ".join(
            f"{label} {record.rate:.1%} (weight {self.weights[label]:.2f})" for label, record in self.members.items()
        )
        trained = f"; trained against {', '.join(self.trainedAgainst)}" if self.trainedAgainst else ""
        verdict = "beats the mix" if self.beatsTheMix() else "doesn't beat the mix"
        mean = f"mix {percent(self.estimate())}, bar {self.bar:.1%}: {verdict}"
        return f"{mean} (worst {self.worst}; {members}{trained}; version {self.version})"


def percent(estimate: Estimate) -> str:
    """A rate with its noise, in points: 61.5% ±4.9."""
    return f"{estimate.value:.1%} ±{100 * estimate.margin:.1f}"
