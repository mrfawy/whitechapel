from dataclasses import dataclass

from whitechapel.train.diagnostics.game_result import GameResult

OUTCOME, EVENTS = "outcome", "events"  # the terms that aren't shaping: the outcome, the game's event rewards


@dataclass(frozen=True)
class GameRewards:
    """What one game paid a seat, by term (the reward breakdown): the outcome,
    the event rewards, and the shaping of each part of its potential
    (TurnBasedEnv.potentialParts), with how the game ended for it, every reward
    it was paid (`paid`), and the shaping the env paid it (`shapingPaid`)."""

    result: GameResult
    terms: dict[str, float]
    paid: float
    shapingPaid: float

    @property
    def shaping(self) -> float:
        """The shaping terms together."""
        return sum(amount for name, amount in self.terms.items() if name not in {OUTCOME, EVENTS})

    @property
    def gap(self) -> float:
        """How far the shaping terms are from the shaping paid: 0, up to
        rounding, when the game's potential parts add up to its potential."""
        return abs(self.shaping - self.shapingPaid)
