from rl.side import Side
from training.league.models import PlayerKind
from training.league.registry import Registry


def standings(registry: Registry) -> str:
    """The population, best first per side: each player's rating (its win rate
    against the other side's equilibrium mix) and its weight in its own side's
    mix, with checkpoint paths (for `make watch`)."""
    lines = []
    for side in Side:
        lines.append(f"{side.value}:   rating  weight")
        for p in sorted(registry.players(side), key=lambda p: (-p.rating, p.id)):
            where = f"  {p.path}" if p.kind == PlayerKind.network else ""
            lines.append(f"  {p.rating:12.0%}  {p.weight:6.0%}  {p.kind.value:7s} {p.name}{where}")
    finished = registry.generations(finishedOnly=True)
    value = f", Jack's equilibrium win rate {finished[-1].value:.0%}" if finished else ""
    lines.append(f"{len(finished)} generations{value}, {registry.matchCount()} matches")
    return "\n".join(lines)
