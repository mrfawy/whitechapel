"""The players hardest to beat: the framework's one rule for the best of a
population (the benchmark's best member is the one of the highest worst
match too). A player's worst case is its lowest win rate against any opponent
it has ever played: a near-perfect score against one opponent can't make it
the best, a weak spot does show."""

from thoth.train.league.match_totals import MatchTotals
from thoth.train.league.models import Player
from thoth.train.league.worst_case_score import WorstCaseScore


def hardestToBeat(totals: MatchTotals, players: list[Player]) -> list[WorstCaseScore]:
    """The players that have played, best worst case first (then best average, then the earlier to join)."""
    scores = [score for player in players if (score := _scoreOf(totals, player)) is not None]
    return sorted(scores, key=lambda s: (-s.worstCase, -s.average, s.player.id))


def _scoreOf(totals: MatchTotals, player: Player) -> WorstCaseScore | None:
    """The player's worst case, average and opponents; None before its first game."""
    records = (totals.record(player.id, opponent) for opponent in totals.opponentsOf(player.id))
    rates = [record.rate for record in records if record.games]
    if not rates:
        return None
    return WorstCaseScore(player, min(rates), sum(rates) / len(rates), len(rates))
