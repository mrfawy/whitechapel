from collections.abc import Iterable

from whitechapel.train.league.mixes import inMix
from whitechapel.train.league.models import BenchmarkMatch
from whitechapel.train.win_record import WinRecord


class BenchmarkTotals:
    """A benchmark's games and wins against each opponent, over all its matches,
    and its games from each seating."""

    def __init__(self, matches: Iterable[BenchmarkMatch]):
        self.records: dict[int, WinRecord] = {}
        self.seatings: dict[tuple[int, bool], int] = {}
        for m in matches:
            self.records[m.opponentId] = self.record(m.opponentId) + WinRecord(m.wins, m.games)
            key = (m.opponentId, m.benchmarkFirst)
            self.seatings[key] = self.seatings.get(key, 0) + m.games

    def record(self, opponentId: int) -> WinRecord:
        """The benchmark's wins and games against the opponent, from every seat."""
        return self.records.get(opponentId, WinRecord(0, 0))

    def played(self, opponentId: int, *, benchmarkFirst: bool) -> int:
        """The benchmark's games against the opponent from one seating."""
        return self.seatings.get((opponentId, benchmarkFirst), 0)

    def against(self, mix: dict[int, float]) -> float | None:
        """The benchmark's win rate against the members of a mix, weighed by it;
        None unless it has met every member."""
        members = {j: w for j, w in mix.items() if inMix(w)}
        if not members or any(not self.record(j).games for j in members):
            return None
        return sum(w * self.record(j).rate for j, w in members.items()) / sum(members.values())
