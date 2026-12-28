from sqlalchemy import func, select
from sqlalchemy.orm import Session

from thoth.train.league.match_result import MatchResult
from thoth.train.league.models import Match, Player
from thoth.train.league.record_set import RecordSet


class MatchRecords(RecordSet):
    """The league's matches between its two populations."""

    def add(self, result: MatchResult) -> Match:
        """A match and the games it adds to both players, in one transaction."""
        match = stagedMatch(self.session, result)
        self._commit()
        return match

    def all(self) -> list[Match]:
        return list(self.session.scalars(select(Match).order_by(Match.id)))

    def count(self) -> int:
        return self.session.scalar(select(func.count()).select_from(Match)) or 0

    def has(self, first: int, second: int) -> bool:
        """Whether the pair has met (first side, second side)."""
        query = select(Match.id).where(Match.firstId == first, Match.secondId == second).limit(1)
        return self.session.scalar(query) is not None


def stagedMatch(session: Session, result: MatchResult) -> Match:
    """A match and the games it adds to both players, in `session`'s
    transaction: the caller commits it, with whatever else belongs to it."""
    match = Match(
        firstId=result.firstId,
        secondId=result.secondId,
        games=result.games,
        firstWins=result.firstWins,
        metricHits=result.metricHits,
        seed=result.seed,
    )
    session.add(match)
    for playerId in (result.firstId, result.secondId):
        session.get_one(Player, playerId).games += result.games
    return match
