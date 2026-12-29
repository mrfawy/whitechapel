from dataclasses import dataclass
from pathlib import Path

from thoth.train.win_record import WinRecord


@dataclass(frozen=True)
class RoundEvaluation:
    """An imitate round's network, saved where the next round plays it from,
    and its evaluation's record over every eval game, which the rounds'
    patience reads (imitate.learn)."""

    network: Path
    record: WinRecord
