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
from typing import Dict, List, Tuple

from rl.policies import checkpointPath
from rl.side import Side
from training.league.models import Player, Role
from training.league.registry import Registry


def deploymentScores(registry: Registry, side: Side) -> List[Tuple[Player, float, float, int]]:
    """(main snapshot, worst case, average, opponents played) for the side's
    active mains, best worst case first (then best average)."""
    mains = {p.id: p for p in registry.players(side) if p.role == Role.main}
    results: Dict[int, Dict[int, List[int]]] = defaultdict(lambda: defaultdict(lambda: [0, 0]))
    for m in registry.matches():
        main, opponent, won = ((m.jackId, m.policeId, m.jackWins) if side == Side.jack
                               else (m.policeId, m.jackId, m.games - m.jackWins))
        if main in mains:
            results[main][opponent][0] += m.games
            results[main][opponent][1] += won
    scores = []
    for id, main in mains.items():
        rates = [won / games for games, won in results[id].values() if games]
        if rates:
            scores.append((main, min(rates), sum(rates) / len(rates), len(rates)))
    return sorted(scores, key=lambda s: (-s[1], -s[2], s[0].id))


def export(registry: Registry, dest: Path) -> str:
    """Copy each side's pick to `dest` as jack.pt and police.pt, with a summary
    in pick.txt; returns the summary."""
    dest.mkdir(parents=True, exist_ok=True)
    lines = [f"deployment pick, {datetime.now():%Y-%m-%d %H:%M}: per side, the active main with the highest "
             f"worst case against every opponent it has played"]
    for side in Side:
        scores = deploymentScores(registry, side)
        if not scores:
            lines.append(f"{side.value}: no main yet")
            continue
        main, worst, average, opponents = scores[0]
        shutil.copyfile(checkpointPath(main.path), dest / f"{side.value}.pt")
        lines.append(f"{side.value}: {main.name} (generation {main.generation}), worst case {worst:.0%}, "
                     f"average {average:.0%} over {opponents} opponents, rating {main.rating:.0%}; from {main.path}")
    summary = "\n".join(lines)
    (dest / "pick.txt").write_text(summary + "\n")
    return summary
