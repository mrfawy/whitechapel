import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from rl.side import Side
from training.network_select.nash_mixes import moved, smoothed, strengths


@dataclass(frozen=True)
class RoundRecord:
    """The meta-game after a round (round 0: after the warm-up): each
    candidate's checkpoint, the payoff matrix (`matrix[j][p]`, Jack j's win
    rate against police p, over `games` games), each side's Nash mix, and the
    candidates dropped so far, by the round after which each was dropped.

    A dropped candidate's row or column keeps the rates of its last round, and
    its Nash share is 0 from then on: the mixes are those of the candidates
    still in play."""

    round: int
    games: int
    jackIds: tuple[str, ...]
    policeIds: tuple[str, ...]
    checkpoints: dict[str, str]
    matrix: tuple[tuple[float, ...], ...]
    jackNash: tuple[float, ...]
    policeNash: tuple[float, ...]
    value: float  # Jack's win rate when both sides play their Nash mix
    dropped: dict[str, int]

    def ids(self, side: Side) -> tuple[str, ...]:
        return self.jackIds if side == Side.jack else self.policeIds

    def inPlay(self, side: Side) -> tuple[str, ...]:
        """The side's candidates in this round's matrix (those dropped after it among them)."""
        return tuple(i for i in self.ids(side) if self.dropped.get(i, self.round) >= self.round)

    def alive(self, side: Side) -> tuple[str, ...]:
        """The side's candidates that go on to the next round."""
        return tuple(i for i in self.ids(side) if i not in self.dropped)

    def nash(self, side: Side) -> np.ndarray:
        return np.array(self.jackNash if side == Side.jack else self.policeNash)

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
        return strengths(np.array(self.matrix), self.nash(Side.jack), self.nash(Side.police), self.games)

    def behind(self, side: Side) -> set[str]:
        """The side's candidates in play this round that are clearly behind its
        best: their rate's 95% interval lies wholly under the best one's."""
        rates, margins = self.strengths()[side]
        ids, inPlay = self.ids(side), self.inPlay(side)
        playing = [k for k, i in enumerate(ids) if i in inPlay]
        best = max(playing, key=lambda k: rates[k])
        return {ids[k] for k in playing if rates[k] + margins[k] < rates[best] - margins[best]}

    def movedFrom(self, before: "RoundRecord") -> float:
        """How far the Nash mixes moved since `before`: the larger of the two sides'."""
        return max(moved(before.nash(side), self.nash(side)) for side in Side)

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(asdict(self), indent=1) + "\n")

    @classmethod
    def load(cls, path: Path) -> "RoundRecord":
        saved = json.loads(path.read_text())
        return cls(
            round=saved["round"],
            games=saved["games"],
            jackIds=tuple(saved["jackIds"]),
            policeIds=tuple(saved["policeIds"]),
            checkpoints=saved["checkpoints"],
            matrix=tuple(tuple(row) for row in saved["matrix"]),
            jackNash=tuple(saved["jackNash"]),
            policeNash=tuple(saved["policeNash"]),
            value=saved["value"],
            dropped=saved["dropped"],
        )
