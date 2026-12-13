from dataclasses import dataclass, replace

from whitechapel.core.side import Side as AnySide
from whitechapel.env.rl.side import Side


@dataclass(frozen=True)
class RewardConfig:
    """Reward weights and discounts (doc/rl-review.md R5); a weight of 0 switches a part off."""

    outcome: float = 1.0
    jackDistance: float = 1.0  # 0.1 was too weak to guide exploration (stage 0)
    # nearest officer to Jack's true spot: off, as the police can reach Jack's spot only by
    # luck and its privileged critic already sees the distance (doc/rl-review.md R5)
    policeDistance: float = 0.0
    policeLocation: float = 0.1
    policeHideout: float = 0.05
    gammaJack: float = 0.99
    # 1: the outcome counts in full from the police's first decision of a ~290-decision game
    # (0.997 left 0.42 of it), and a game's shaping adds up to -phi(first decision), so a loss is negative
    gammaPolice: float = 1.0
    eps: float = 1e-3

    def gamma(self, side: AnySide) -> float:
        return self.gammaJack if Side(side.value) == Side.jack else self.gammaPolice

    def withoutBelief(self) -> "RewardConfig":
        """The same rewards without the shaping that reads the police belief: for
        games played with the belief tracker off."""
        return replace(self, policeLocation=0.0, policeHideout=0.0)
