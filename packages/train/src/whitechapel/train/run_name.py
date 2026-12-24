from datetime import datetime
from pathlib import Path

from whitechapel.agents.networks import NetworkSpec
from whitechapel.agents.spec import isCheckpoint
from whitechapel.train.objective import Objective
from whitechapel.train.ppo_config import PPOConfig
from whitechapel.train.train_config import TrainConfig


def runName(config: TrainConfig, network: NetworkSpec, episode: str) -> str:
    """e.g. jack-vs-heuristic-gnn3-night-<time>, after the run's label; an
    opponent checkpoint by its run folder, an imitation's objective after the
    shape, and a learning rate other than PPO's default."""
    label = config.against
    against = Path(label).parent.name if isCheckpoint(label) else label
    name = f"{config.side.value}-vs-{against}-{network.label}-{episode}"
    if config.runLabel:
        name = f"{config.runLabel}-{name}"
    if config.objective != Objective.ppo:
        name += f"-{config.objective.value}"
    if config.fixedSeed is not None:
        name += f"-fixed{config.fixedSeed}"
    if config.start:
        name += "-init"
    if config.ppo.learningRate != PPOConfig().learningRate:
        name += f"-lr{config.ppo.learningRate:g}"
    return f"{name}-{datetime.now():%Y%m%d-%H%M%S}"
