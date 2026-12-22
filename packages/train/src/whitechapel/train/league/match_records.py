from sqlalchemy import func, select

from whitechapel.train.league.match_result import MatchResult
from whitechapel.train.league.models import Match, Player
from whitechapel.train.league.record_set import RecordSet


class MatchRecords(RecordSet):
    """The league's matches, each a pair of players on the game's two seats."""

    def add(self, result: MatchResult) -> Match:
        """A match and the games it adds to both players, in one transaction."""
        match = Match(
            firstId=result.firstId,
            secondId=result.secondId,
            games=result.games,
            firstWins=result.firstWins,
            metricHits=result.metricHits,
            seed=result.seed,
        )
        self.session.add(match)
        for playerId in (result.firstId, result.secondId):
            self.session.get_one(Player, playerId).games += result.games
        self._commit()
        return match

    def all(self) -> list[Match]:
        return list(self.session.scalars(select(Match).order_by(Match.id)))

    def count(self) -> int:
        return self.session.scalar(select(func.count()).select_from(Match)) or 0

    def has(self, first: int, second: int) -> bool:
        """Whether the pair has met, `first` on the first seat and `second` on the second."""
        query = select(Match.id).where(Match.firstId == first, Match.secondId == second).limit(1)
        return self.session.scalar(query) is not None
