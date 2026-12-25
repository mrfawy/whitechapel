from collections.abc import Iterable

from thoth.train.league.mixes import inMix
from thoth.train.league.models import Match
from thoth.train.win_record import WinRecord

EVEN = 0.5  # a player's win rate against itself in a symmetric game: either seat as often


class MatchTotals:
    """Every pair's games and the first side's wins (a draw counting half) over
    all its matches, pruned players' included: the one place the league's
    results are added up (the meta-game, the deployment pick, the progress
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

    def payoff(self, mine: dict[int, float], theirs: dict[int, float]) -> float:
        """The win rate of the mix `mine` against the mix `theirs` (weights by player id)."""
        total = sum(mine.values()) * sum(theirs.values())
        return sum(w * v * (self.rate(i, j) or 0.0) for i, w in mine.items() for j, v in theirs.items()) / total

    def against(self, playerId: int, mix: dict[int, float]) -> float | None:
        """The player's win rate against the members of a mix of the other side,
        weighed by it; None unless it has met every member."""
        members = {j: w for j, w in mix.items() if inMix(w)}
        rates = {j: self.rate(playerId, j) for j in members}
        if not members or any(r is None for r in rates.values()):
            return None
        return sum(w * (rates[j] or 0.0) for j, w in members.items()) / sum(members.values())

    def variance(self, playerId: int, mix: dict[int, float]) -> float:
        """The variance of the player's rating: its win rates against the mix's
        players, weighted by the mix (the rates' binomial variances, weights squared)."""
        variance = 0.0
        for opponentId, weight in mix.items():
            record = self.record(playerId, opponentId)
            if record.games:
                variance += weight**2 * record.rate * (1 - record.rate) / record.games
        return variance
