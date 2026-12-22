from collections.abc import Iterable

from whitechapel.train.league.mixes import inMix
from whitechapel.train.league.models import Match
from whitechapel.train.win_record import WinRecord


class MatchTotals:
    """Every pair's games and wins over all its matches, pruned players'
    included: the one place the league's results are added up (the meta-game,
    the deployment pick, the progress plots and verdicts). A player's record
    against another adds up every seat it played them from: one in an
    asymmetric game, both in a symmetric one."""

    def __init__(self, matches: Iterable[Match]):
        self.pairs: dict[tuple[int, int], tuple[int, float]] = {}  # (first, second): (games, the first's wins)
        for m in matches:
            games, won = self.pairs.get((m.firstId, m.secondId), (0, 0.0))
            self.pairs[(m.firstId, m.secondId)] = (games + m.games, won + m.firstWins)

    def record(self, playerId: int, opponentId: int) -> WinRecord:
        """The player's wins and games against the opponent, from every seat it played them from."""
        asFirst, wonFirst = self.pairs.get((playerId, opponentId), (0, 0.0))
        asSecond, lostSecond = self.pairs.get((opponentId, playerId), (0, 0.0))
        return WinRecord(wonFirst + asSecond - lostSecond, asFirst + asSecond)

    def rate(self, playerId: int, opponentId: int) -> float | None:
        """The player's win rate against the opponent (None: they never met)."""
        record = self.record(playerId, opponentId)
        return record.rate if record.games else None

    def opponentsOf(self, playerId: int) -> list[int]:
        """Everyone the player has played, in the order they first met."""
        met = [second if first == playerId else first for first, second in self.pairs if playerId in (first, second)]
        return list(dict.fromkeys(met))

    def payoff(self, mine: dict[int, float], theirs: dict[int, float]) -> float:
        """The win rate of the mix `mine` against the mix `theirs` (weights by player id)."""
        total = sum(mine.values()) * sum(theirs.values())
        return sum(w * v * (self.rate(i, j) or 0.0) for i, w in mine.items() for j, v in theirs.items()) / total

    def against(self, playerId: int, mix: dict[int, float]) -> float | None:
        """The player's win rate against the members of a mix of its opponents,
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
