from dataclasses import dataclass, fields, is_dataclass
from enum import Enum
from typing import Any

from rl.episode import Episode
from rl.networks import NetworkSpec
from rl.reward_config import RewardConfig
from rl.side import Side
from training.metric import Metric
from training.ppo_config import PPOConfig

# How often the curriculum's and the league's runs evaluate, and on how many
# games (a run by hand, `make train`, uses TrainConfig's own defaults).
SHORT_RUN_EPOCH = 10_000
SHORT_RUN_EVAL_EPISODES = 40


@dataclass(frozen=True)
class TrainConfig:
    """One training run (training/train.py): who learns, how long, how it is
    evaluated and when it passes, and the network it starts from. The opponent
    policy itself comes with the run's TrainRequest."""

    side: Side = Side.jack  # the learner
    # the opponent in the run's name and record: a policy name or checkpoint on
    # the command line, a stage's opponent in a curriculum, "league-mix" or
    # "main" in the league
    opponentLabel: str = "random"
    episode: Episode = Episode.night
    metric: Metric = Metric.win
    target: float = 0.20  # pass: beat a random learner of the same side by this much ...
    passAt: float | None = None  # ... or reach this rate instead
    fullBudget: bool = False  # train the whole budget even once the run passes (the league)
    decisions: int = 300_000  # the budget, in learner decisions
    epoch: int = 20_000  # decisions between evaluations
    envs: int = 7  # worker processes, for training and again for evaluation
    evalEpisodes: int = 100  # games per evaluation
    seed: int = 0
    fixedSeed: int | None = None  # a pipeline check: replay this one game every episode
    rewards: RewardConfig = RewardConfig()
    network: NetworkSpec | None = None  # a new network of this spec (None: NetworkSpec's defaults) ...
    init: str | None = None  # ... or this checkpoint's network and weights
    ppo: PPOConfig = PPOConfig()

    def __post_init__(self):
        if self.network is not None and self.init is not None:
            raise ValueError("a run starts from a new network or from a checkpoint (init), not both")

    def record(self) -> dict[str, Any]:
        """The config as plain values (enums as their strings), for TensorBoard
        and for a checkpoint's meta (torch.load reads back only plain types)."""
        return _plain(self)


def _plain(value: Any) -> Any:
    if isinstance(value, Enum):
        return value.value
    if is_dataclass(value) and not isinstance(value, type):
        return {f.name: _plain(getattr(value, f.name)) for f in fields(value)}
    return value
