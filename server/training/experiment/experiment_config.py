from dataclasses import dataclass

from rl.networks import NetworkSpec
from rl.side import Side
from training.ppo_config import PPOConfig


@dataclass(frozen=True)
class ExperimentConfig:
    """One experiment (training/experiment/): the networks it compares and the
    protocol they share.

    networks: the shapes compared (NetworkSpec.parse names); seeds: each
    network's training runs; imports: the copies' teacher (the side's import)
    and extra opponents (the other side's), as a league's warm-up takes them;
    opponent: what every run trains against; yardsticks: what the last
    checkpoint of every run is measured against, `yardstickGames` games each on
    the same seeds."""

    name: str
    side: Side
    networks: tuple[NetworkSpec, ...]
    opponent: str
    yardsticks: tuple[str, ...]
    imports: tuple[str, ...] = ()
    seeds: tuple[int, ...] = (0, 1, 2)
    yardstickGames: int = 200
    decisions: int = 150_000  # a league main's run
    epoch: int = 20_000  # decisions between the curve's evaluations
    evalEpisodes: int = 100  # games per evaluation of the curve
    envs: int = 6  # worker processes, for training and for the yardstick matches
    learningRate: float = PPOConfig().learningRate

    def __post_init__(self):
        if not self.networks or not self.seeds or not self.yardsticks:
            raise ValueError("an experiment needs networks, seeds and yardsticks")
        if len({network.name for network in self.networks}) != len(self.networks):
            raise ValueError(f"a network is listed twice: {', '.join(network.name for network in self.networks)}")
        if len(set(self.yardsticks)) != len(self.yardsticks):
            raise ValueError(f"a yardstick is listed twice: {', '.join(self.yardsticks)}")
