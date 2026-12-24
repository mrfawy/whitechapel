from dataclasses import dataclass
from typing import Any

from whitechapel.core.observation_keys import EVENT_REWARD, OUTCOME_REWARD, SHAPING


@dataclass(frozen=True)
class RewardParts:
    """A side's reward over some steps, by its parts (core/observation_keys.py):
    the outcome, the game's events (Whitechapel's nights) and the shaping; and
    shapingMoved, the shaping's sizes summed, since a game's shaping itself
    adds up to zero (core/turn_based_env.py)."""

    outcome: float = 0.0
    events: float = 0.0
    shaping: float = 0.0
    shapingMoved: float = 0.0

    def plus(self, info: dict[str, Any]) -> "RewardParts":
        """These and the parts of one step, as the side's info holds them."""
        shaping = float(info.get(SHAPING, 0.0))
        return RewardParts(
            self.outcome + float(info.get(OUTCOME_REWARD, 0.0)),
            self.events + float(info.get(EVENT_REWARD, 0.0)),
            self.shaping + shaping,
            self.shapingMoved + abs(shaping),
        )

    def plain(self) -> dict[str, float]:
        return {
            "outcome": self.outcome,
            "events": self.events,
            "shaping": self.shaping,
            "shapingMoved": self.shapingMoved,
        }
