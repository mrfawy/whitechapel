"""The players hardest to beat: the framework's one rule for the best of a
population (the benchmark's best member is the one of the highest worst
match too). A player's worst case is its lowest win rate against any opponent
it has played enough games against: a near-perfect score against one opponent
can't make it the best, a weak spot does show. The table fills with the games
training plays, so a pair may have met for a few games only; those are too
noisy to be a weak spot, and they don't count until `minGames`."""

from thoth.train.league.match_totals import MatchTotals
from thoth.train.league.models import Player
from thoth.train.league.worst_case_score import WorstCaseScore


def hardestToBeat(totals: MatchTotals, players: list[Player], minGames: int) -> list[WorstCaseScore]:
    """The players with an opponent of `minGames` games or more, best worst
    case first (then best average, then the earlier to join)."""
    scores = [score for player in players if (score := worstCase(totals, player, minGames)) is not None]
    return sorted(scores, key=lambda s: (-s.worstCase, -s.average, s.player.id))


def worstCase(totals: MatchTotals, player: Player, minGames: int) -> WorstCaseScore | None:
    """The player's worst case, average and opponents, over the opponents it
    has played `minGames` games or more against; None without one."""
    records = (totals.record(player.id, opponent) for opponent in totals.opponentsOf(player.id))
    rates = [record.rate for record in records if record.games >= minGames]
    if not rates:
        return None
    return WorstCaseScore(player, min(rates), sum(rates) / len(rates), len(rates))
