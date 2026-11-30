from dataclasses import dataclass

from rl.side import Side


@dataclass
class RewardConfig:
    """Reward weights and discounts (doc/rl-review.md R5); a weight of 0 switches a part off."""

    outcome: float = 1.0
    jack_distance: float = 1.0  # 0.1 was too weak to guide exploration (stage 0)
    police_distance: float = 1.0  # nearest officer to Jack's true spot, like jack_distance
    police_location: float = 0.1
    police_hideout: float = 0.05
    gamma_jack: float = 0.99
    gamma_police: float = 0.997
    eps: float = 1e-3

    def gamma(self, agent: Side) -> float:
        return self.gamma_jack if agent == Side.jack else self.gamma_police
