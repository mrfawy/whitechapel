from dataclasses import dataclass

from thoth.core.side import Side
from thoth.train.tally import Tally


@dataclass(frozen=True)
class SeatGames:
    """A run's evaluation games against one of its eval opponents from one
    seat (train/evaluation_matches.py): the opponent's place among the run's
    eval opponents, the seat the learner took (its side, or either seat of a
    symmetric game), the games as the game counts them (Tally: each side's
    wins, the metrics' hits) and the first game's seed."""

    opponent: int
    seat: Side
    tally: Tally
    seed: int
