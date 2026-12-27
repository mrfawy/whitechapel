from collections.abc import Iterator
from dataclasses import dataclass, field

from thoth.train.benchmark.contestant import Contestant
from thoth.train.win_record import WinRecord

Pair = tuple[Contestant, Contestant]  # a player and its opponent


@dataclass(frozen=True)
class ResultTable:
    """Every game a benchmark has played (its database's matches), by pair:
    the player's record against its opponent (a draw counting half). A
    pair's record is every match between the two, from either side."""

    played: dict[Pair, WinRecord] = field(default_factory=dict)

    def plus(self, player: Contestant, opponent: Contestant, record: WinRecord) -> "ResultTable":
        """The table with one more match."""
        pair = (player, opponent)
        return ResultTable({**self.played, pair: self.played.get(pair, WinRecord(0, 0)) + record})

    def record(self, player: Contestant, opponent: Contestant) -> WinRecord:
        """The player's record against its opponent, over every match between them."""
        mine = self.played.get((player, opponent), WinRecord(0, 0))
        theirs = self.played.get((opponent, player), WinRecord(0, 0))
        return mine + WinRecord(theirs.games - theirs.wins, theirs.games)

    def pairs(self) -> Iterator[tuple[Pair, WinRecord]]:
        """Each pair as it was played, with the player's record."""
        yield from self.played.items()

    def contestants(self) -> list[Contestant]:
        """Every agent with a game in the table, in the order it first played."""
        seen = dict.fromkeys(agent for pair in self.played for agent in pair)
        return list(seen)
