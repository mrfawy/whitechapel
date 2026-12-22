from dataclasses import dataclass

from whitechapel.core.option import option
from whitechapel.core.side import Side


@dataclass(frozen=True)
class ConnectFourRewards:
    """Connect Four's reward settings (core.reward_settings.RewardSettings): +-outcome
    at the end (0 to both in a draw) and one discount for both seats."""

    outcome: float = option(default=1.0, helpText="+- this to the winner and the loser at the end (0 in a draw)")
    discount: float = option(default=0.99, helpText="both seats' discount")

    def gamma(self, side: Side) -> float:
        return self.discount
