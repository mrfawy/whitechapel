import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from whitechapel.core.side import Side
from whitechapel.train.network_select.nash_mixes import moved, smoothed, strengths


@dataclass(frozen=True)
class RoundRecord:
    """The meta-game after a round (round 0: after the warm-up) between the
    candidates of the game's two `sides`: each candidate's checkpoint, the
    payoff matrix (`matrix[r][c]`, the first side's candidate r's win rate
    against the second side's c, over `games` games), each side's Nash mix, and
    the candidates dropped so far, by the round after which each was dropped.

    A dropped candidate's row or column keeps the rates of its last round, and
    its Nash share is 0 from then on: the mixes are those of the candidates
    still in play.

    The file keeps the keys of the first game selected (jackIds, policeIds,
    jackNash and policeNash, for the first side and the second): the records of
    selections in progress have them. The sides are the game's, not the file's."""

    sides: tuple[Side, Side]
    round: int
    games: int
    firstIds: tuple[str, ...]
    secondIds: tuple[str, ...]
    checkpoints: dict[str, str]
    matrix: tuple[tuple[float, ...], ...]
    firstNash: tuple[float, ...]
    secondNash: tuple[float, ...]
    value: float  # the first side's win rate when both sides play their Nash mix
    dropped: dict[str, int]

    def ids(self, side: Side) -> tuple[str, ...]:
        return self.firstIds if side == self.sides[0] else self.secondIds

    def inPlay(self, side: Side) -> tuple[str, ...]:
        """The side's candidates in this round's matrix (those dropped after it among them)."""
        return tuple(i for i in self.ids(side) if self.dropped.get(i, self.round) >= self.round)

    def alive(self, side: Side) -> tuple[str, ...]:
        """The side's candidates that go on to the next round."""
        return tuple(i for i in self.ids(side) if i not in self.dropped)

    def nash(self, side: Side) -> np.ndarray:
        return np.array(self.firstNash if side == self.sides[0] else self.secondNash)

    def opponentMix(self, side: Side, epsilon: float) -> np.ndarray:
        """The side's candidates as the other side's opponents next round: its
        Nash mix over those still in, with `epsilon` of it spread evenly."""
        ids, alive = self.ids(side), self.alive(side)
        keep = np.array([i in alive for i in ids])
        nash = np.where(keep, self.nash(side), 0.0)
        nash = nash / nash.sum() if nash.sum() > 0 else keep / keep.sum()
        mix = np.zeros(len(ids))
        mix[keep] = smoothed(nash[keep], epsilon)
        return mix

    def strengths(self) -> dict[Side, tuple[np.ndarray, np.ndarray]]:
        """Each side's win rates against the other side's Nash mix, and their margins."""
        first, second = self.sides
        both = strengths(np.array(self.matrix), self.nash(first), self.nash(second), self.games)
        return dict(zip(self.sides, both, strict=True))

    def behind(self, side: Side) -> set[str]:
        """The side's candidates in play this round that are clearly behind its
        best: their rate's interval (two standard errors) lies wholly under the best one's."""
        rates, margins = self.strengths()[side]
        ids, inPlay = self.ids(side), self.inPlay(side)
        playing = [k for k, i in enumerate(ids) if i in inPlay]
        best = max(playing, key=lambda k: rates[k])
        return {ids[k] for k in playing if rates[k] + margins[k] < rates[best] - margins[best]}

    def movedFrom(self, before: "RoundRecord") -> float:
        """How far the Nash mixes moved since `before`: the larger of the two sides'."""
        return max(moved(before.nash(side), self.nash(side)) for side in self.sides)

    def save(self, path: Path) -> None:
        saved = {
            "round": self.round,
            "games": self.games,
            "jackIds": list(self.firstIds),
            "policeIds": list(self.secondIds),
            "checkpoints": self.checkpoints,
            "matrix": [list(row) for row in self.matrix],
            "jackNash": list(self.firstNash),
            "policeNash": list(self.secondNash),
            "value": self.value,
            "dropped": self.dropped,
        }
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(saved, indent=1) + "\n")

    @classmethod
    def load(cls, path: Path, sides: tuple[Side, Side]) -> "RoundRecord":
        """A saved round between the candidates of `sides` (the game's)."""
        saved = json.loads(path.read_text())
        return cls(
            sides=sides,
            round=saved["round"],
            games=saved["games"],
            firstIds=tuple(saved["jackIds"]),
            secondIds=tuple(saved["policeIds"]),
            checkpoints=saved["checkpoints"],
            matrix=tuple(tuple(row) for row in saved["matrix"]),
            firstNash=tuple(saved["jackNash"]),
            secondNash=tuple(saved["policeNash"]),
            value=saved["value"],
            dropped=saved["dropped"],
        )
