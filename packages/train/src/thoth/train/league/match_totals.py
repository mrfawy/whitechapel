from collections.abc import Iterable

from thoth.train.league.models import Match
from thoth.train.win_record import WinRecord

EVEN = 0.5  # a player's win rate against itself in a symmetric game: either seat as often


class MatchTotals:
    """Every pair's games and the first side's wins (a draw counting half) over
    all its matches: the one place the league's results are added up (the
    table, the ratings, the deployment pick, the PFSP rates, the progress
    plots and verdicts). A match's first player plays the game's first side,
    so the totals need no game: a player's record against another is its
    matches in either seat together (in a two-sided game only one seat of a
    pair ever plays)."""

    def __init__(self, matches: Iterable[Match]):
        self.pairs: dict[tuple[int, int], tuple[int, float]] = {}
        for m in matches:
            games, won = self.pairs.get((m.firstId, m.secondId), (0, 0.0))
            self.pairs[(m.firstId, m.secondId)] = (games + m.games, won + m.firstWins)

    def record(self, playerId: int, opponentId: int) -> WinRecord:
        """The player's wins and games against the opponent, whichever side it plays."""
        firstGames, firstWon = self.pairs.get((playerId, opponentId), (0, 0.0))
        secondGames, secondLost = self.pairs.get((opponentId, playerId), (0, 0.0))
        return WinRecord(firstWon + secondGames - secondLost, firstGames + secondGames)

    def seated(self, firstId: int, secondId: int) -> int:
        """The games the pair has played in these seats: `firstId` on the game's first side."""
        return self.pairs.get((firstId, secondId), (0, 0.0))[0]

    def rate(self, playerId: int, opponentId: int) -> float | None:
        """The player's win rate against the opponent (None: they never met); a
        player against itself (a symmetric game's) plays an even game."""
        if playerId == opponentId:
            return EVEN
        record = self.record(playerId, opponentId)
        return record.rate if record.games else None

    def opponentsOf(self, playerId: int) -> list[int]:
        """Everyone the player has played, in the order they first met."""
        met = (second if first == playerId else first for first, second in self.pairs if playerId in (first, second))
        return list(dict.fromkeys(met))
