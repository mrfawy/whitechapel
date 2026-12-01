from dataclasses import dataclass

from training.league.models import Player


@dataclass(frozen=True)
class DeploymentScore:
    """How an active main has done against every opponent it ever played
    (training/league/deployment.py): its lowest win rate against any of them,
    its average, and how many there were."""

    player: Player
    worstCase: float
    average: float
    opponents: int
