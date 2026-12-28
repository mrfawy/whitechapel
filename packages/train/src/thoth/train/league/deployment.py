"""Which networks to deploy.

The pick, per side, is the main snapshot hardest to beat (hardest_to_beat.py):
the one of the highest worst case, its lowest win rate against any opponent
it has played `minGames` games or more against, every exploiter the league
produced and the pools included. Only mains are candidates: each has played
its fixed pool on `poolGames` and the opponents its training found hardest,
so their worst cases compare fairly.
"""

import shutil
from datetime import datetime
from pathlib import Path

from thoth.agents.paths import checkpointPath
from thoth.core.side import Side
from thoth.train.league.hardest_to_beat import hardestToBeat
from thoth.train.league.league_ratings import LeagueRatings, ratingText
from thoth.train.league.match_totals import MatchTotals
from thoth.train.league.models import Role
from thoth.train.league.registry import Registry
from thoth.train.league.worst_case_score import WorstCaseScore


def deploymentScores(registry: Registry, side: Side, minGames: int) -> list[WorstCaseScore]:
    """The side's mains, hardest to beat first (best worst case, then best
    average, then oldest), over the opponents of `minGames` games or more."""
    mains = [p for p in registry.population.players(side) if p.role == Role.main]
    return hardestToBeat(MatchTotals(registry.matches.all()), mains, minGames)


def export(registry: Registry, sides: tuple[Side, ...], dest: Path, minGames: int) -> str:
    """Copy each side's pick to `dest` as <side>.pt (jack.pt and police.pt; a
    symmetric game's one, for its one population), with a summary in
    pick.txt; returns the summary."""
    dest.mkdir(parents=True, exist_ok=True)
    ratings = LeagueRatings.of(registry, sides[0])
    lines = [
        f"deployment pick, {datetime.now():%Y-%m-%d %H:%M}: per side, the main hardest to beat, its "
        f"worst case against the opponents it has played {minGames} games or more the highest"
    ]
    for side in sides:
        scores = deploymentScores(registry, side, minGames)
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
            f"average {pick.average:.0%} over {pick.opponents} opponents, rating {ratingText(ratings.rating(main))}; "
            f"from {main.path}"
        )
    summary = "\n".join(lines)
    (dest / "pick.txt").write_text(summary + "\n")
    return summary
