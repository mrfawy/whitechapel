from rl.side import Side
from training.league.models import Match, Player


class MatchTotals:
    """Every pair's games and Jack's wins over all its matches, pruned players'
    included: the league's results as the progress plots read them."""

    def __init__(self, matches: list[Match]):
        self.pairs: dict[tuple[int, int], tuple[int, int]] = {}
        for m in matches:
            games, won = self.pairs.get((m.jackId, m.policeId), (0, 0))
            self.pairs[(m.jackId, m.policeId)] = (games + m.games, won + m.jackWins)

    def record(self, player: Player, opponentId: int) -> tuple[int, int]:
        """`player`'s wins and games against `opponentId`, whichever side it plays."""
        if player.side == Side.jack:
            games, won = self.pairs.get((player.id, opponentId), (0, 0))
            return won, games
        games, won = self.pairs.get((opponentId, player.id), (0, 0))
        return games - won, games

    def rate(self, player: Player, opponentId: int) -> float | None:
        """`player`'s win rate against `opponentId` (None: they never met)."""
        won, games = self.record(player, opponentId)
        return won / games if games else None
