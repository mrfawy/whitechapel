from dataclasses import dataclass

from thoth.train.league.models import Player


@dataclass(frozen=True)
class WorstCaseScore:
    """How a player has done against every opponent it ever played
    (hardest_to_beat.py): its lowest win rate against any of them (its worst
    case), its average, and how many there were."""

    player: Player
    worstCase: float
    average: float
    opponents: int
