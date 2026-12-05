from whitechapel.train.league.models import Match, Player


class MatchTotals:
    """Every pair's games and the first side's wins over all its matches, pruned
    players' included: the league's results as the progress plots read them. A
    player plays the first side if its matches have it first, so the totals
    need no game."""

    def __init__(self, matches: list[Match]):
        self.pairs: dict[tuple[int, int], tuple[int, int]] = {}
        self.firsts: set[int] = set()
        for m in matches:
            games, won = self.pairs.get((m.firstId, m.secondId), (0, 0))
            self.pairs[(m.firstId, m.secondId)] = (games + m.games, won + m.firstWins)
            self.firsts.add(m.firstId)

    def record(self, player: Player, opponentId: int) -> tuple[int, int]:
        """`player`'s wins and games against `opponentId`, whichever side it plays."""
        if player.id in self.firsts:
            games, won = self.pairs.get((player.id, opponentId), (0, 0))
            return won, games
        games, won = self.pairs.get((opponentId, player.id), (0, 0))
        return games - won, games

    def rate(self, player: Player, opponentId: int) -> float | None:
        """`player`'s win rate against `opponentId` (None: they never met)."""
        won, games = self.record(player, opponentId)
        return won / games if games else None
