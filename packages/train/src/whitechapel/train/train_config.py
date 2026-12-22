from dataclasses import dataclass, fields, is_dataclass
from enum import Enum
from typing import Any

from whitechapel.agents.networks import NetworkSpec
from whitechapel.core.metrics import WIN
from whitechapel.core.option import option
from whitechapel.core.population import Population
from whitechapel.core.reward_settings import RewardSettings
from whitechapel.train.ppo_config import PPOConfig


@dataclass(frozen=True)
class TrainConfig:
    """One training run (train/train.py): who learns, how long, how it is
    evaluated and when it passes, and the network it starts from. The game and
    the opponent policy come with the run's TrainRequest; the episode and the
    metric are the game's (`Game.episodes`, `Game.metrics`), and so are the
    rewards (`Game.defaultRewards`). The fields made with `option` are the
    training command's options (core/config_options.py)."""

    population: Population  # the learner
    # the opponent in the run's name and record: a policy name or checkpoint on
    # the command line, a stage's opponent in a curriculum, "league-mix" or
    # "main" in the league
    opponentLabel: str = "random"
    episode: str | None = None  # None: the game's shortest
    metric: str = WIN
    target: float = option(default=0.20, helpText="pass: beat a random learner of the same side by this much ...")
    passAt: float | None = option(default=None, helpText="... or reach this rate instead")
    fullBudget: bool = option(default=False, helpText="train the whole budget even once the run passes (the league)")
    decisions: int = option(default=300_000, helpText="the budget, in learner decisions")
    epoch: int = option(default=20_000, helpText="decisions between evaluations")
    envs: int = option(default=7, helpText="worker processes, for training and again for evaluation")
    evalEpisodes: int = option(
        default=100,
        helpText="games per evaluation (0: none: the run only trains its whole budget, as a league's, which the "
        "league judges itself)",
    )
    seed: int = option(default=0, helpText="the run's seed")
    fixedSeed: int | None = option(default=None, helpText="a pipeline check: replay this one game every episode")
    rewards: RewardSettings | None = None  # None: the game's defaults
    network: NetworkSpec | None = None  # a new network of this spec (None: NetworkSpec's defaults) ...
    init: str | None = option(default=None, helpText="... or this checkpoint's network and weights (its shape wins)")
    ppo: PPOConfig = PPOConfig()

    def __post_init__(self):
        if self.network is not None and self.init is not None:
            raise ValueError("a run starts from a new network or from a checkpoint (init), not both")
        if self.evalEpisodes < 0 or (self.evalEpisodes == 0 and not self.fullBudget):
            raise ValueError(
                f"{self.evalEpisodes} games per evaluation: a run without evaluations (0) trains its whole budget"
            )

    def record(self) -> dict[str, Any]:
        """The config as plain values (enums as their strings), for TensorBoard
        and for a checkpoint's meta (torch.load reads back only plain types)."""
        return _plain(self)


def _plain(value: Any) -> Any:
    if isinstance(value, Enum):
        return value.value
    if is_dataclass(value) and not isinstance(value, type):
        return {f.name: _plain(getattr(value, f.name)) for f in fields(value)}
    if isinstance(value, tuple):
        return [_plain(item) for item in value]
    return value
