from whitechapel.core.population import Population
from whitechapel.train.league.deployment import deploymentScores
from whitechapel.train.league.meta_game import MetaGame
from whitechapel.train.league.models import Player, PlayerKind
from whitechapel.train.league.registry import Registry

PICKS_SHOWN = 5  # the mains listed per population for deployment


def standings(registry: Registry, populations: tuple[Population, ...]) -> str:
    """The players, best first per population: each one's rating (its win rate
    against its opponents' equilibrium mix), its weight in its own population's
    mix, its worst case (lowest win rate against any opponent), its role, and the
    checkpoint path (to play it, e.g. in packages/ui/config/play.toml); then each
    population's best mains for deployment (train/league/deployment.py). The
    first population's opponents are the second (asymmetric) or itself (symmetric)."""
    members = {p.name: registry.players.all(p) for p in populations}
    firsts, opponents = members[populations[0].name], members[populations[-1].name]
    matches = registry.matches.all()
    # while some pairs haven't played yet (a generation in progress) there's no table
    table = MetaGame.of(firsts, opponents, matches) if MetaGame.isComplete(firsts, opponents, matches) else None
    lines = [line for p in populations for line in _population(p, members[p.name], table)]
    for players in populations:
        lines += _deploymentPick(registry, players)
    finished = registry.generations.all(finishedOnly=True)
    value = f", {populations[0].name}'s equilibrium win rate {finished[-1].value:.0%}" if finished else ""
    lines.append(f"{len(finished)} generations{value}, {registry.matches.count()} matches")
    return "\n".join(lines)


def _population(players: Population, members: list[Player], table: MetaGame | None) -> list[str]:
    """The population's players, best first, with their rating, weight, worst case and role."""
    lines = [f"{players.name}:   rating  weight   worst  role"]
    for p in sorted(members, key=lambda p: (-p.rating, p.id)):
        worst = f"{table.worstCase(p):6.0%}" if table else "     -"
        role = p.role.tag if p.role else p.kind.value
        where = f"  {p.path}" if p.kind == PlayerKind.network else ""
        lines.append(f"  {p.rating:12.0%}  {p.weight:6.0%}  {worst}  {role:16s} {p.name}{where}")
    return lines


def _deploymentPick(registry: Registry, players: Population) -> list[str]:
    """The population's best PICKS_SHOWN mains for deployment, best worst case first; nothing before its first main."""
    scores = deploymentScores(registry, players)
    if not scores:
        return []
    header = f"{players.name} deployment pick (worst case against every opponent played):   worst  average  opponents"
    return [header] + [
        f"  {s.worstCase:6.0%}  {s.average:6.0%}  {s.opponents:4d}  {s.player.name}  {s.player.path}"
        for s in scores[:PICKS_SHOWN]
    ]
