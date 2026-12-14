from collections.abc import Iterable

from whitechapel.train.league.mixes import inMix
from whitechapel.train.league.models import Match
from whitechapel.train.win_record import WinRecord


class MatchTotals:
    """Every pair's games and the first side's wins over all its matches, pruned
    players' included: the one place the league's results are added up (the
    meta-game, the deployment pick, the progress plots and verdicts). A player
    plays the first side if its matches have it first, so the totals need no game."""

    def __init__(self, matches: Iterable[Match]):
        self.pairs: dict[tuple[int, int], tuple[int, int]] = {}
        self.firsts: set[int] = set()
        for m in matches:
            games, won = self.pairs.get((m.firstId, m.secondId), (0, 0))
            self.pairs[(m.firstId, m.secondId)] = (games + m.games, won + m.firstWins)
            self.firsts.add(m.firstId)

    def record(self, playerId: int, opponentId: int) -> WinRecord:
        """The player's wins and games against the opponent, whichever side it plays."""
        if playerId in self.firsts:
            games, won = self.pairs.get((playerId, opponentId), (0, 0))
            return WinRecord(won, games)
        games, won = self.pairs.get((opponentId, playerId), (0, 0))
        return WinRecord(games - won, games)

    def rate(self, playerId: int, opponentId: int) -> float | None:
        """The player's win rate against the opponent (None: they never met)."""
        record = self.record(playerId, opponentId)
        return record.rate if record.games else None

    def opponentsOf(self, playerId: int) -> list[int]:
        """Everyone the player has played, in the order they first met."""
        return [second if first == playerId else first for first, second in self.pairs if playerId in (first, second)]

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
