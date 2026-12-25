import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from thoth.core.episode_end import DRAWN
from thoth.train.estimate import Estimate
from thoth.train.win_record import WinRecord

EVEN = Estimate(DRAWN, 0.0)  # an even record: what an agent that beats a member is above


@dataclass(frozen=True)
class BenchmarkScore:
    """An agent measured on a benchmark's version (on its own games, or on
    fresh ones): its record against each member of its side's pool, by the
    member's label in the pool's order, and the members it trained against
    (from its checkpoint's record: an overlap of training and ruler shows).
    Its mean is every member's games together (each member's share of them
    by its weight), with the binomial noise of the trainer's one rule
    (train/estimate.py)."""

    agent: str
    side: str
    version: int
    fresh: bool
    members: dict[str, WinRecord]
    trainedAgainst: tuple[str, ...] = ()

    @property
    def total(self) -> WinRecord:
        return sum(self.members.values(), WinRecord(0, 0))

    def estimate(self) -> Estimate:
        """The mean over the pool, with its variance."""
        return self.total.estimate()

    @property
    def worst(self) -> str:
        """The member it does worst against, by label."""
        return min(self.members, key=lambda label: self.members[label].rate)

    def beats(self, member: str) -> bool:
        """Whether its record against `member` is above an even one beyond noise."""
        return self.members[member].estimate().clearlyAbove(EVEN)

    def line(self) -> str:
        """Its mean with its noise, its worst member, each member's rate and what it trained against."""
        members = ", ".join(f"{label} {record.rate:.1%}" for label, record in self.members.items())
        trained = f"; trained against {', '.join(self.trainedAgainst)}" if self.trainedAgainst else ""
        return f"{percent(self.estimate())} (worst {self.worst}; {members}{trained})"

    def record(self) -> dict[str, Any]:
        return {
            "agent": self.agent,
            "side": self.side,
            "version": self.version,
            "fresh": self.fresh,
            "members": {label: [record.wins, record.games] for label, record in self.members.items()},
            "trainedAgainst": list(self.trainedAgainst),
        }

    @classmethod
    def fromRecord(cls, record: dict[str, Any]) -> "BenchmarkScore":
        members = {label: WinRecord(wins, games) for label, (wins, games) in record["members"].items()}
        return cls(
            record["agent"],
            record["side"],
            record["version"],
            record["fresh"],
            members,
            tuple(record["trainedAgainst"]),
        )

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.record(), indent=1) + "\n")

    @classmethod
    def load(cls, path: Path) -> "BenchmarkScore":
        return cls.fromRecord(json.loads(path.read_text()))


def percent(estimate: Estimate) -> str:
    """A rate with its noise, in points: 61.5% ±4.9."""
    return f"{estimate.value:.1%} ±{100 * estimate.margin:.1f}"


def points(estimate: Estimate) -> str:
    """A difference of rates with its noise, in points: +3.0 ±6.8."""
    return f"{100 * estimate.value:+.1f} ±{100 * estimate.margin:.1f}"
