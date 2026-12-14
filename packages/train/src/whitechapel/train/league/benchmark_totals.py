from collections.abc import Iterable

from whitechapel.train.league.mixes import inMix
from whitechapel.train.league.models import BenchmarkMatch
from whitechapel.train.win_record import WinRecord


class BenchmarkTotals:
    """A benchmark's games and wins against each opponent, over all its matches."""

    def __init__(self, matches: Iterable[BenchmarkMatch]):
        self.records: dict[int, WinRecord] = {}
        for m in matches:
            self.records[m.opponentId] = self.records.get(m.opponentId, WinRecord(0, 0)) + WinRecord(m.wins, m.games)

    def against(self, mix: dict[int, float]) -> float | None:
        """The benchmark's win rate against the members of a mix, weighed by it;
        None unless it has met every member."""
        members = {j: w for j, w in mix.items() if inMix(w)}
        if not members or any(not self.records.get(j, WinRecord(0, 0)).games for j in members):
            return None
        return sum(w * self.records[j].wins / self.records[j].games for j, w in members.items()) / sum(members.values())
