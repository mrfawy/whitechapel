from dataclasses import dataclass, replace

from whitechapel.core.side import Side as AnySide
from whitechapel.env.rl.side import Side


@dataclass(frozen=True)
class RewardConfig:
    """Reward weights and discounts (doc/rl-review.md R5); a weight of 0 switches a part off."""

    outcome: float = 1.0
    jackDistance: float = 1.0  # 0.1 was too weak to guide exploration (stage 0)
    policeDistance: float = 1.0  # nearest officer to Jack's true spot, like jackDistance
    policeLocation: float = 0.1
    policeHideout: float = 0.05
    gammaJack: float = 0.99
    gammaPolice: float = 0.997
    eps: float = 1e-3

    def gamma(self, side: AnySide) -> float:
        return self.gammaJack if Side(side.value) == Side.jack else self.gammaPolice

    def withoutBelief(self) -> "RewardConfig":
        """The same rewards without the shaping that reads the police belief: for
        games played with the belief tracker off."""
        return replace(self, policeLocation=0.0, policeHideout=0.0)
