"""Which networks to deploy (doc/rl-review.md R6.3).

The pick, per population, is the active main snapshot with the highest worst case: its
lowest win rate against any opponent it has ever played, so every exploiter the
league produced and the pools count. It's the network that's hardest
to beat by anything in the league. Only active mains are candidates: they have
played the whole current population, so their worst cases compare fairly.
"""

import shutil
from datetime import datetime
from pathlib import Path

from whitechapel.agents.paths import checkpointPath
from whitechapel.core.population import Population
from whitechapel.train.league.deployment_score import DeploymentScore
from whitechapel.train.league.match_totals import MatchTotals
from whitechapel.train.league.models import Role
from whitechapel.train.league.registry import Registry


def deploymentScores(registry: Registry, players: Population) -> list[DeploymentScore]:
    """The population's active mains, best worst case first (then best average, then oldest)."""
    mains = {p.id: p for p in registry.players.all(players) if p.role == Role.main}
    totals = MatchTotals(registry.matches.all())
    scores = []
    for mainId, main in mains.items():
        records = (totals.record(mainId, opponent) for opponent in totals.opponentsOf(mainId))
        rates = [record.rate for record in records if record.games]
        if rates:
            scores.append(DeploymentScore(main, min(rates), sum(rates) / len(rates), len(rates)))
    return sorted(scores, key=lambda s: (-s.worstCase, -s.average, s.player.id))


def export(registry: Registry, populations: tuple[Population, ...], dest: Path) -> str:
    """Copy each population's pick to `dest` as <population>.pt (player.jack.pt and
    player.police.pt; a symmetric game's player.pt), with a summary in pick.txt;
    returns the summary."""
    dest.mkdir(parents=True, exist_ok=True)
    lines = [
        f"deployment pick, {datetime.now():%Y-%m-%d %H:%M}: per population, the active main with the highest "
        f"worst case against every opponent it has played"
    ]
    for players in populations:
        scores = deploymentScores(registry, players)
        if not scores:
            lines.append(f"{players.name}: no main yet")
            continue
        pick = scores[0]
        main = pick.player
        if main.path is None:
            raise ValueError(f"{main.name} has no checkpoint")
        shutil.copyfile(checkpointPath(main.path), dest / f"{players.name}.pt")
        lines.append(
            f"{players.name}: {main.name} (generation {main.generation}), worst case {pick.worstCase:.0%}, "
            f"average {pick.average:.0%} over {pick.opponents} opponents, rating {main.rating:.0%}; from {main.path}"
        )
    summary = "\n".join(lines)
    (dest / "pick.txt").write_text(summary + "\n")
    return summary
