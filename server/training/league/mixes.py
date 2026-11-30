"""The opponent mix a main trains against (doc/rl-review.md R6.3)."""

from typing import Dict, List, Optional

from training.league.league_config import LeagueConfig
from training.league.models import Player


def mainMix(opponents: List[Player], nash: Dict[int, float], main: Optional[Player],
            exploiter: Optional[Player], config: LeagueConfig) -> Dict[int, float]:
    """Weights over the other side's population, by fixed shares: its Nash mix,
    its current main, its current exploiter, and everyone alike. A group with
    nobody in it (no exploiter yet) gives its share to the others."""
    groups = [
        (config.nashShare, {o.id: nash.get(o.id, 0.0) for o in opponents}),
        (config.mainShare, {main.id: 1.0} if main is not None else {}),
        (config.exploiterShare, {exploiter.id: 1.0} if exploiter is not None else {}),
        (config.uniformShare, {o.id: 1.0 / len(opponents) for o in opponents} if opponents else {}),
    ]
    weights = {o.id: 0.0 for o in opponents}
    total = 0.0
    for share, members in groups:
        mass = sum(members.values())
        if share <= 0 or mass <= 0:
            continue
        for id, w in members.items():
            weights[id] += share * w / mass
        total += share
    if total == 0:
        raise ValueError("a main's opponent mix needs a positive share with somebody in it")
    return {id: w / total for id, w in weights.items()}
