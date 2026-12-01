"""The opponent mix a main trains against (doc/rl-review.md R6.3)."""

from training.league.league_config import LeagueConfig
from training.league.models import Player

MIN_WEIGHT = 1e-6  # below this, a player isn't part of a mix


def mainMix(
    opponents: list[Player], nash: dict[int, float], main: Player | None, exploiter: Player | None, config: LeagueConfig
) -> dict[int, float]:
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
        for playerId, w in members.items():
            weights[playerId] += share * w / mass
        total += share
    if total == 0:
        raise ValueError("a main's opponent mix needs a positive share with somebody in it")
    return {playerId: w / total for playerId, w in weights.items()}
