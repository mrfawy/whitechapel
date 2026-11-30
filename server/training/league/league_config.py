from dataclasses import dataclass, field
from pathlib import Path
from typing import List

LEAGUES = Path(__file__).resolve().parents[1] / "leagues"


@dataclass
class LeagueConfig:
    """How a league runs (doc/rl-review.md R6.3). Its data lives in `dir`."""

    name: str = "default"
    budget: int = 50_000  # decisions per best response (each side, each generation)
    epoch: int = 10_000  # decisions between the training run's own evaluations
    envs: int = 7
    trainEval: int = 40  # games per evaluation inside a training run (picks the run's best checkpoint)
    evalGames: int = 20  # games per evaluation match (the meta-game table)
    maxNetworks: int = 20  # per side; bots and the latest champion are never pruned
    hidden: int = 64  # the plain networks' shape; a best response keeps its parent's
    layers: int = 3
    seed: int = 0
    imports: List[str] = field(default_factory=list)  # checkpoints that join the population at the start
    dir: Path = field(default=None)

    def __post_init__(self):
        self.dir = Path(self.dir) if self.dir else LEAGUES / self.name
