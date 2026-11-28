from dataclasses import dataclass, field
from pathlib import Path

LEAGUES = Path(__file__).resolve().parents[1] / "leagues"


@dataclass
class LeagueConfig:
    """How a league runs (doc/rl-review.md R6.3). Its data lives in `dir`."""

    name: str = "default"
    budget: int = 50_000  # learner decisions per generation
    epoch: int = 10_000  # decisions between the training run's own evaluations
    envs: int = 7
    trainEval: int = 20  # games per evaluation inside a training run
    evalGames: int = 20  # games per evaluation match
    hurdleGain: float = 0.10  # accept: beat the mix in training by this much more than a random learner ...
    margin: float = 0.0  # ... or rating above the parent's by this much
    maxNetworks: int = 10  # per side
    oldShare: float = 0.2  # uniform share of the opponent mix
    hidden: int = 64
    layers: int = 2
    seed: int = 0
    dir: Path = field(default=None)

    def __post_init__(self):
        self.dir = Path(self.dir) if self.dir else LEAGUES / self.name
