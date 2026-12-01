from dataclasses import dataclass, field
from pathlib import Path
from typing import List

from rl.networks import NetworkSpec

LEAGUES = Path(__file__).resolve().parents[1] / "leagues"
DEPLOY = Path(__file__).resolve().parents[1] / "deploy"  # each league's deployment pick (--best)


@dataclass
class LeagueConfig:
    """How a league runs (doc/rl-review.md R6.3). Its data lives in `dir`."""

    name: str = "default"
    budget: int = 50_000  # decisions per training run (each side and role, each generation)
    epoch: int = 10_000  # decisions between the training run's own evaluations
    envs: int = 7
    trainEval: int = 40  # games per evaluation inside a training run
    evalGames: int = 20  # games per evaluation match (the meta-game table)
    maxNetworks: int = 20  # per side; bots, the latest main and the current exploiter are never pruned
    pruneAfter: int = 3  # only a network outside the Nash mix at the start of this many generations in a row is pruned
    network: NetworkSpec = NetworkSpec()  # the plain networks (a run keeps its parent's)
    seed: int = 0
    imports: List[str] = field(default_factory=list)  # checkpoints that join the population at the start
    startJack: str = ""  # checkpoint Jack's main starts from in generation 1 (default: the plain network)
    startPolice: str = ""  # the same for the police's main
    # a main's opponent mix: shares of the other side's population (an empty group's share goes to the others)
    nashShare: float = 0.4  # by the Nash equilibrium mix: the strong ones, copies get nothing
    mainShare: float = 0.2  # the other side's current main
    exploiterShare: float = 0.2  # the other side's current exploiter
    uniformShare: float = 0.2  # every member alike, for variety
    exploiters: bool = True  # train an exploiter per side every generation
    exploiterTarget: float = 0.7  # an exploiter restarts from scratch once it beats the main this often ...
    exploiterSpan: int = 3  # ... or after this many generations
    dir: Path = field(default=None)

    def __post_init__(self):
        self.dir = Path(self.dir) if self.dir else LEAGUES / self.name
