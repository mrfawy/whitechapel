from rl.common import Side
from training.league.models import PlayerKind
from training.league.registry import Registry


def standings(registry: Registry) -> str:
    """The pool, best first per side, with checkpoint paths (for `make watch`)."""
    lines = []
    for side in Side:
        lines.append(f"{side.value}:")
        for p in sorted(registry.players(side), key=lambda p: -p.rating):
            where = f"  {p.path}" if p.kind == PlayerKind.network else ""
            lines.append(f"  {p.rating:7.0f}  {p.kind.value:7s} {p.name}{where}")
    generations = registry.generations()
    accepted = sum(1 for g in generations if g.accepted)
    lines.append(f"{len(generations)} generations ({accepted} accepted), {registry.matchCount()} matches")
    return "\n".join(lines)
