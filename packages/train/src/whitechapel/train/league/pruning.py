"""Which networks a side retires (doc/rl-review.md R6.3)."""

from whitechapel.train.league.mixes import MIN_WEIGHT
from whitechapel.train.league.models import Player


def pruned(
    networks: list[Player],
    protected: set[int],
    weights: dict[int, float],
    ratings: dict[int, float],
    recentMixes: list[dict[int, float]],
    maxNetworks: int,
) -> list[Player]:
    """The networks to retire to bring a side towards `maxNetworks`, lowest
    rated first (then oldest). Only networks that have settled outside the
    equilibrium mix go: outside it now (`weights`) and at the start of each of
    the recent generations (`recentMixes`, by player id; a player missing from a
    mix wasn't in the population yet), since one solve of noisy matches can
    leave a useful player out once. Never a `protected` one (the pool's checkpoints, the
    latest main, each exploiter's latest snapshot). While too few have settled
    out, the side keeps more than maxNetworks."""

    def settledOut(p: Player) -> bool:
        return weights[p.id] <= MIN_WEIGHT and all(mix.get(p.id, 1.0) <= MIN_WEIGHT for mix in recentMixes)

    candidates = sorted(
        (p for p in networks if p.id not in protected and settledOut(p)), key=lambda p: (ratings[p.id], p.id)
    )
    return candidates[: max(0, len(networks) - maxNetworks)]
