"""Which networks to deploy (doc/rl-review.md R6.3).

The pick, per side, is the active main snapshot with the highest worst case: its
lowest win rate against any opponent it has ever played, so every exploiter the
league produced, the bots and the imports count. It's the network that's hardest
to beat by anything in the league. Only active mains are candidates: they have
played the whole current population, so their worst cases compare fairly.
"""

import shutil
from collections import defaultdict
from datetime import datetime
from pathlib import Path

from whitechapel.agents.paths import checkpointPath
from whitechapel.core.side import Side
from whitechapel.train.league.deployment_score import DeploymentScore
from whitechapel.train.league.models import Role
from whitechapel.train.league.registry import Registry


def deploymentScores(registry: Registry, side: Side) -> list[DeploymentScore]:
    """The side's active mains, best worst case first (then best average, then oldest)."""
    mains = {p.id: p for p in registry.players(side) if p.role == Role.main}
    results: dict[int, dict[int, list[int]]] = defaultdict(lambda: defaultdict(lambda: [0, 0]))
    for m in registry.matches():
        main, opponent, won = (
            (m.firstId, m.secondId, m.firstWins)
            if m.firstId in mains
            else (m.secondId, m.firstId, m.games - m.firstWins)
        )
        if main in mains:
            results[main][opponent][0] += m.games
            results[main][opponent][1] += won
    scores = []
    for mainId, main in mains.items():
        rates = [won / games for games, won in results[mainId].values() if games]
        if rates:
            scores.append(DeploymentScore(main, min(rates), sum(rates) / len(rates), len(rates)))
    return sorted(scores, key=lambda s: (-s.worstCase, -s.average, s.player.id))


def export(registry: Registry, sides: tuple[Side, Side], dest: Path) -> str:
    """Copy each side's pick to `dest` as <side>.pt (jack.pt and police.pt), with
    a summary in pick.txt; returns the summary."""
    dest.mkdir(parents=True, exist_ok=True)
    lines = [
        f"deployment pick, {datetime.now():%Y-%m-%d %H:%M}: per side, the active main with the highest "
        f"worst case against every opponent it has played"
    ]
    for side in sides:
        scores = deploymentScores(registry, side)
        if not scores:
            lines.append(f"{side.value}: no main yet")
            continue
        pick = scores[0]
        main = pick.player
        if main.path is None:
            raise ValueError(f"{main.name} has no checkpoint")
        shutil.copyfile(checkpointPath(main.path), dest / f"{side.value}.pt")
        lines.append(
            f"{side.value}: {main.name} (generation {main.generation}), worst case {pick.worstCase:.0%}, "
            f"average {pick.average:.0%} over {pick.opponents} opponents, rating {main.rating:.0%}; from {main.path}"
        )
    summary = "\n".join(lines)
    (dest / "pick.txt").write_text(summary + "\n")
    return summary
