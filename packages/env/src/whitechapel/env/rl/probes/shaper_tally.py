from dataclasses import dataclass, field

import numpy as np

from whitechapel.env.engine import Engine
from whitechapel.env.rl.shaping import SHAPERS, Shaper
from whitechapel.env.rl.side import Side

STILL = 1e-9  # a potential that changes less than this between two decisions didn't move


@dataclass
class ShaperTally:
    """How much each registered shaper's potential moves between successive
    decisions of its side within a night (where the env pays its shaping: no
    jump between nights is paid, core/turn_based_env.py), over the games it is
    shown: each potential at its size (`Shaper.potential`, the scale applied)."""

    shapers: dict[str, tuple[Side, Shaper]] = field(default_factory=dict)  # by "<side>:<name>"
    moves: dict[str, list[float]] = field(default_factory=dict)  # each shaper's |change| per decision
    last: dict[Side, tuple[int, dict[str, float]]] = field(default_factory=dict)  # a side's night and potentials

    @classmethod
    def ofEveryShaper(cls) -> "ShaperTally":
        """A tally of every shaper registered, for each side."""
        shapers: dict[str, tuple[Side, Shaper]] = {}
        for side in Side:
            shapers |= {f"{side.value}:{name}": (side, SHAPERS.make(side, name)) for name in SHAPERS.names(side)}
        return cls(shapers, {key: [] for key in shapers})

    def startGame(self) -> None:
        """A new game: no side has decided yet."""
        self.last.clear()

    def see(self, side: Side, game: Engine) -> None:
        """A decision of `side` in this state: each of its shapers' change since its last one of the night."""
        night = game.trackingFacade.night()
        now = {key: shaper.potential(game) for key, (shaperSide, shaper) in self.shapers.items() if shaperSide == side}
        lastNight, before = self.last.get(side, (night, {}))
        if lastNight == night:
            for key, potential in before.items():
                self.moves[key].append(abs(now[key] - potential))
        self.last[side] = (night, now)

    def summary(self) -> dict[str, dict[str, float]]:
        """Each shaper's decisions measured, mean |change| per decision and share of decisions it moved at."""
        return {key: _summary(moves) for key, moves in self.moves.items()}


def _summary(moves: list[float]) -> dict[str, float]:
    if not moves:
        return {"decisions": 0, "meanMove": 0.0, "movingShare": 0.0}
    changes = np.array(moves)
    return {"decisions": len(moves), "meanMove": float(changes.mean()), "movingShare": float(np.mean(changes > STILL))}
