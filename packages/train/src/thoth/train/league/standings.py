from thoth.core.side import Side
from thoth.train.league.deployment import deploymentScores
from thoth.train.league.hardest_to_beat import worstCase
from thoth.train.league.league_ratings import LeagueRatings, ratingText
from thoth.train.league.match_totals import MatchTotals
from thoth.train.league.models import Player, PlayerKind
from thoth.train.league.registry import Registry

PICKS_SHOWN = 5  # the mains listed per side for deployment
UNRATED = float("-inf")  # where a player without a game yet sorts: last


def standings(registry: Registry, sides: tuple[Side, ...], minGames: int) -> str:
    """The population, best first per side of `sides` (the game's populations:
    both sides, or a symmetric game's one): each player's rating (the
    framework's one rating, on Elo's scale, with its noise), its worst case
    (lowest win rate against any opponent of `minGames` games or more), its
    role, and the checkpoint path (to play it, e.g. in
    packages/ui/config/play.toml); then each side's best mains for deployment
    (train/league/deployment.py)."""
    ratings = LeagueRatings.of(registry, sides[0])
    totals = MatchTotals(registry.matches.all())
    lines = []
    for side in sides:
        lines += _population(side, registry.population.players(side), ratings, totals, minGames)
    for side in sides:
        lines += _deploymentPick(registry, side, minGames)
    finished = registry.generations.all(finishedOnly=True)
    lines.append(f"{len(finished)} generations, {registry.matches.count()} matches")
    return "\n".join(lines)


def _population(
    side: Side, members: list[Player], ratings: LeagueRatings, totals: MatchTotals, minGames: int
) -> list[str]:
    """The side's players, best rated first, with their rating, worst case and role."""
    lines = [f"{side.value}:   rating   worst  role"]
    for p in sorted(members, key=lambda p: (-_value(ratings, p), p.id)):
        role = p.role.tag if p.role else p.kind.value
        where = f"  {p.path}" if p.kind == PlayerKind.network else ""
        lines.append(
            f"  {ratingText(ratings.rating(p)):>10s}  {_worstText(totals, p, minGames)}  {role:16s}  {p.name}{where}"
        )
    return lines


def _worstText(totals: MatchTotals, player: Player, minGames: int) -> str:
    """The player's worst case, or "-" before it has an opponent of `minGames` games."""
    score = worstCase(totals, player, minGames)
    return f"{score.worstCase:6.0%}" if score is not None else "     -"


def _value(ratings: LeagueRatings, player: Player) -> float:
    rating = ratings.rating(player)
    return rating.value if rating is not None else UNRATED


def _deploymentPick(registry: Registry, side: Side, minGames: int) -> list[str]:
    """The side's best PICKS_SHOWN mains for deployment, best worst case first; nothing before its first main."""
    scores = deploymentScores(registry, side, minGames)
    if not scores:
        return []
    header = f"{side.value} deployment pick (worst case against every opponent played):   worst  average  opponents"
    return [header] + [
        f"  {s.worstCase:6.0%}  {s.average:6.0%}  {s.opponents:4d}  {s.player.name}  {s.player.path}"
        for s in scores[:PICKS_SHOWN]
    ]
