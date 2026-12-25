import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from thoth.train.estimate import Estimate
from thoth.train.win_record import WinRecord


@dataclass(frozen=True)
class BenchmarkScore:
    """An agent measured on a benchmark's active pool (on its own games, or
    on fresh ones): the pool's fingerprint and the log record it came from,
    its record against each member, by the member's label in the pool's order
    (the anchors first, their labels apart), and the members it trained
    against (from its checkpoint's record: an overlap of training and ruler
    shows). Its means are the games of every member together (each member's
    share of them by its weight), or of the anchors alone, which never change,
    with the binomial noise of the trainer's one rule (train/estimate.py)."""

    agent: str
    side: str
    pool: str
    logRecord: int
    fresh: bool
    members: dict[str, WinRecord]
    anchors: tuple[str, ...]
    trainedAgainst: tuple[str, ...] = ()

    def estimate(self) -> Estimate:
        """The mean over the whole pool, with its variance: what decisions are made from."""
        return sum(self.members.values(), WinRecord(0, 0)).estimate()

    def anchorsEstimate(self) -> Estimate:
        """The mean over the anchors alone, with its variance: comparable across the whole log."""
        return sum((self.members[label] for label in self.anchors), WinRecord(0, 0)).estimate()

    @property
    def worst(self) -> str:
        """The member it does worst against, by label."""
        return min(self.members, key=lambda label: self.members[label].rate)

    def line(self) -> str:
        """Both its means with their noise, its worst member, each member's
        rate, what it trained against, and the log record its pool came from."""
        members = ", ".join(f"{label} {record.rate:.1%}" for label, record in self.members.items())
        trained = f"; trained against {', '.join(self.trainedAgainst)}" if self.trainedAgainst else ""
        means = f"pool {percent(self.estimate())}, anchors {percent(self.anchorsEstimate())}"
        return f"{means} (worst {self.worst}; {members}{trained}; pool of log record {self.logRecord})"

    def record(self) -> dict[str, Any]:
        return {
            "agent": self.agent,
            "side": self.side,
            "pool": self.pool,
            "logRecord": self.logRecord,
            "fresh": self.fresh,
            "members": {label: [record.wins, record.games] for label, record in self.members.items()},
            "anchors": list(self.anchors),
            "trainedAgainst": list(self.trainedAgainst),
        }

    @classmethod
    def fromRecord(cls, record: dict[str, Any]) -> "BenchmarkScore":
        members = {label: WinRecord(wins, games) for label, (wins, games) in record["members"].items()}
        return cls(
            record["agent"],
            record["side"],
            record["pool"],
            record["logRecord"],
            record["fresh"],
            members,
            tuple(record["anchors"]),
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
