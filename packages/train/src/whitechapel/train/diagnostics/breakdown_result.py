from dataclasses import dataclass

import numpy as np

from whitechapel.train.diagnostics.game_result import GameResult
from whitechapel.train.diagnostics.game_rewards import GameRewards

TOTAL = "total"  # the report's last column: every reward a game paid
ADDS_UP = 1e-6  # the largest gap a game's shaping terms may leave, rounding apart


@dataclass(frozen=True)
class BreakdownResult:
    """What the reward breakdown found (reward_breakdown.py): each probe game's
    rewards by term, read per outcome group (won, drawn, lost)."""

    population: str
    games: tuple[GameRewards, ...]

    @property
    def terms(self) -> list[str]:
        """Every term a game paid, in the order they first appear."""
        return list(dict.fromkeys(name for game in self.games for name in game.terms))

    @property
    def gap(self) -> float:
        """The largest gap between a game's shaping terms and the shaping it paid."""
        return max(game.gap for game in self.games)

    def means(self, result: GameResult) -> dict[str, float] | None:
        """The mean of each term a game, and of the total, over the games that
        ended in `result`; None without one."""
        group = [game for game in self.games if game.result == result]
        if not group:
            return None
        means = {name: float(np.mean([game.terms.get(name, 0.0) for game in group])) for name in self.terms}
        return means | {TOTAL: float(np.mean([game.paid for game in group]))}

    def report(self) -> str:
        columns = [*self.terms, TOTAL]
        width = max(len(name) for name in columns) + 2
        lines = [
            f"{self.population}: what each reward term paid a game, by how the game ended ({len(self.games)} games); "
            f"{self._check()}",
            f"  {'':5s} {'games':>6s}" + "".join(f"{name:>{width}}" for name in columns),
        ]
        for result in GameResult:
            share = sum(game.result == result for game in self.games) / len(self.games)
            means = self.means(result)
            amounts = "".join(f"{means[name]:>+{width}.3f}" for name in columns) if means is not None else ""
            lines.append(f"  {result.value:5s} {share:>6.0%}{amounts}")
        return "\n".join(lines)

    def _check(self) -> str:
        if self.gap <= ADDS_UP:
            return f"the shaping terms add up to the shaping paid (largest gap {self.gap:.1e})"
        return (
            f"the shaping terms DON'T add up to the shaping paid (largest gap {self.gap:.3f}): "
            "the game's potentialParts don't sum to its potential"
        )
