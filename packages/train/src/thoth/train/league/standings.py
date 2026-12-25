from thoth.core.side import Side
from thoth.train.league.deployment import deploymentScores
from thoth.train.league.meta_game import MetaGame
from thoth.train.league.models import Player, PlayerKind
from thoth.train.league.registry import Registry

PICKS_SHOWN = 5  # the mains listed per side for deployment


def standings(registry: Registry, sides: tuple[Side, ...]) -> str:
    """The population, best first per side of `sides` (the game's populations:
    both sides, or a symmetric game's one): each player's rating (its win rate
    against its rivals' equilibrium mix), its weight in its own side's mix,
    its worst case (lowest win rate against any opponent), its role, and the
    checkpoint path (to play it, e.g. in packages/ui/config/play.toml); then each side's best
    mains for deployment (train/league/deployment.py)."""
    first, last = sides[0], sides[-1]
    firsts, lasts = registry.population.players(first), registry.population.players(last)
    matches = registry.matches.all()
    # while some pairs haven't played yet (a generation in progress) there's no table
    table = MetaGame.of(firsts, lasts, matches) if MetaGame.isComplete(firsts, lasts, matches) else None
    lines = []
    for side in sides:
        lines += _population(side, registry.population.players(side), table)
    for side in sides:
        lines += _deploymentPick(registry, side)
    finished = registry.generations.all(finishedOnly=True)
    value = f", {first.value}'s equilibrium win rate {finished[-1].value:.0%}" if finished else ""
    lines.append(f"{len(finished)} generations{value}, {registry.matches.count()} matches")
    return "\n".join(lines)


def _population(side: Side, members: list[Player], table: MetaGame | None) -> list[str]:
    """The side's players, best first, with their rating, weight, worst case and role."""
    lines = [f"{side.value}:   rating  weight   worst  role"]
    for p in sorted(members, key=lambda p: (-p.rating, p.id)):
        worst = f"{table.worstCase(p):6.0%}" if table else "     -"
        role = p.role.tag if p.role else p.kind.value
        where = f"  {p.path}" if p.kind == PlayerKind.network else ""
        lines.append(f"  {p.rating:12.0%}  {p.weight:6.0%}  {worst}  {role:16s} {p.name}{where}")
    return lines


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
