from rl.side import Side
from training.league.deployment import deploymentScores
from training.league.meta_game import MetaGame
from training.league.models import PlayerKind
from training.league.registry import Registry


def standings(registry: Registry) -> str:
    """The population, best first per side: each player's rating (its win rate
    against the other side's equilibrium mix), its weight in its own side's mix,
    its worst case (lowest win rate against any opponent), its role, and the
    checkpoint path (for jack or police in config/play.toml); then each side's best mains for
    deployment (training/league/deployment.py)."""
    jacks, police = registry.players(Side.jack), registry.players(Side.police)
    matches = registry.matches()
    # while some pairs haven't played yet (a generation in progress) there's no table
    table = MetaGame.of(jacks, police, matches) if MetaGame.isComplete(jacks, police, matches) else None
    lines = []
    for side, members in ((Side.jack, jacks), (Side.police, police)):
        lines.append(f"{side.value}:   rating  weight   worst  role")
        for p in sorted(members, key=lambda p: (-p.rating, p.id)):
            worst = f"{table.worstCase(p):6.0%}" if table else "     -"
            role = p.role.tag if p.role else p.kind.value
            where = f"  {p.path}" if p.kind == PlayerKind.network else ""
            lines.append(f"  {p.rating:12.0%}  {p.weight:6.0%}  {worst}  {role:16s} {p.name}{where}")
    for side in Side:
        scores = deploymentScores(registry, side)
        if scores:
            lines.append(
                f"{side.value} deployment pick (worst case against every opponent played):   worst  average  opponents"
            )
            for s in scores[:5]:
                p = s.player
                lines.append(f"  {s.worstCase:6.0%}  {s.average:6.0%}  {s.opponents:4d}  {p.name}  {p.path}")
    finished = registry.generations(finishedOnly=True)
    value = f", Jack's equilibrium win rate {finished[-1].value:.0%}" if finished else ""
    lines.append(f"{len(finished)} generations{value}, {registry.matchCount()} matches")
    return "\n".join(lines)
