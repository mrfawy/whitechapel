from thoth.core.side import Side
from thoth.train.league.deployment import deploymentScores
from thoth.train.league.league_ratings import LeagueRatings, ratingText
from thoth.train.league.meta_game import MetaGame
from thoth.train.league.models import Player, PlayerKind
from thoth.train.league.registry import Registry

PICKS_SHOWN = 5  # the mains listed per side for deployment
UNRATED = float("-inf")  # where a player without a game yet sorts: last


def standings(registry: Registry, sides: tuple[Side, ...]) -> str:
    """The population, best first per side of `sides` (the game's populations:
    both sides, or a symmetric game's one): each player's rating (the
    framework's one rating, on Elo's scale, with its noise), its worst case
    (lowest win rate against any opponent), its role, and the checkpoint path
    (to play it, e.g. in packages/ui/config/play.toml); then each side's best
    mains for deployment (train/league/deployment.py)."""
    first, last = sides[0], sides[-1]
    firsts, lasts = registry.population.players(first), registry.population.players(last)
    matches = registry.matches.all()
    # while some pairs haven't played yet (a generation in progress) there's no table
    table = MetaGame.of(firsts, lasts, matches) if MetaGame.isComplete(firsts, lasts, matches) else None
    ratings = LeagueRatings.of(registry, first)
    lines = []
    for side in sides:
        lines += _population(side, registry.population.players(side), table, ratings)
    for side in sides:
        lines += _deploymentPick(registry, side)
    finished = registry.generations.all(finishedOnly=True)
    lines.append(f"{len(finished)} generations, {registry.matches.count()} matches")
    return "\n".join(lines)


def _population(side: Side, members: list[Player], table: MetaGame | None, ratings: LeagueRatings) -> list[str]:
    """The side's players, best rated first, with their rating, worst case and role."""
    lines = [f"{side.value}:   rating   worst  role"]
    for p in sorted(members, key=lambda p: (-_value(ratings, p), p.id)):
        worst = f"{table.worstCase(p):6.0%}" if table else "     -"
        role = p.role.tag if p.role else p.kind.value
        where = f"  {p.path}" if p.kind == PlayerKind.network else ""
        lines.append(f"  {ratingText(ratings.rating(p)):>10s}  {worst}  {role:16s}  {p.name}{where}")
    return lines


def _value(ratings: LeagueRatings, player: Player) -> float:
    rating = ratings.rating(player)
    return rating.value if rating is not None else UNRATED


def _deploymentPick(registry: Registry, side: Side) -> list[str]:
    """The side's best PICKS_SHOWN mains for deployment, best worst case first; nothing before its first main."""
    scores = deploymentScores(registry, side)
    if not scores:
        return []
    header = f"{side.value} deployment pick (worst case against every opponent played):   worst  average  opponents"
    return [header] + [
        f"  {s.worstCase:6.0%}  {s.average:6.0%}  {s.opponents:4d}  {s.player.name}  {s.player.path}"
        for s in scores[:PICKS_SHOWN]
    ]
