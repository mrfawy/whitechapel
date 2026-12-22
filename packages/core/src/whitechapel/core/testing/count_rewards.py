from dataclasses import dataclass

from whitechapel.core.side import Side


@dataclass(frozen=True)
class CountRewards:
    """CountGame's reward settings: +-1 at the end, no discount."""

    outcome: float = 1.0

    def gamma(self, side: Side) -> float:
        return 1.0
