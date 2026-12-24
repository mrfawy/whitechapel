from dataclasses import dataclass, fields, is_dataclass
from enum import Enum
from typing import Any

from whitechapel.agents.networks import NetworkSpec
from whitechapel.core.metrics import WIN
from whitechapel.core.option import option
from whitechapel.core.reward_settings import RewardSettings
from whitechapel.core.side import Side
from whitechapel.train.auxiliary_config import AuxiliaryConfig
from whitechapel.train.ppo_config import PPOConfig
from whitechapel.train.weighted_opponent import WeightedOpponent

MIX_LABEL = "mix"  # several training opponents, in the run's name


@dataclass(frozen=True)
class TrainConfig:
    """One training run, the run definition every tool hands the trainer
    (train/train.py): who learns, against whom, how long, how it is evaluated
    and against whom, when it passes, and the network it starts from. The game
    comes with the run's TrainRequest; the episode and the metric are the
    game's (`Game.episodes`, `Game.metrics`), and so are the rewards
    (`Game.defaultRewards`). The fields made with `option` are the training
    command's options (core/config_options.py).

    The opponents are specs (WeightedOpponent), which the trainer makes into
    policies in the run's process: it trains against `trainingOpponents`, one
    drawn per game by weight, and evaluates against `evalOpponents` the same
    way (the training opponents when empty)."""

    side: Side  # the learner
    trainingOpponents: tuple[WeightedOpponent, ...] = (WeightedOpponent("random"),)
    evalOpponents: tuple[WeightedOpponent, ...] = ()  # empty: the training opponents
    # the opponent in the run's name and record: "league-mix" or "main" in the
    # league; None: the training opponent's spec (or "mix" for several)
    opponentLabel: str | None = None
    runLabel: str = option(default="", helpText="the start of the run's name: what the run of an experiment tests")
    episode: str | None = None  # None: the game's shortest
    metric: str = WIN
    target: float = option(default=0.20, helpText="pass: beat a random learner of the same side by this much ...")
    passAt: float | None = option(default=None, helpText="... or reach this rate instead")
    fullBudget: bool = option(default=False, helpText="train the whole budget even once the run passes (the league)")
    decisions: int = option(default=300_000, helpText="the budget, in learner decisions")
    epoch: int = option(default=20_000, helpText="decisions between evaluations")
    envs: int = option(default=7, helpText="worker processes, for training and again for evaluation")
    evalEpisodes: int = option(default=100, helpText="games per evaluation")
    seed: int = option(default=0, helpText="the run's seed")
    fixedSeed: int | None = option(default=None, helpText="a pipeline check: replay this one game every episode")
    rewards: RewardSettings | None = None  # None: the game's defaults
    network: NetworkSpec | None = None  # a new network of this spec (None: NetworkSpec's defaults) ...
    init: str | None = option(default=None, helpText="... or this checkpoint's network and weights (its shape wins)")
    ppo: PPOConfig = PPOConfig()
    auxiliary: AuxiliaryConfig = AuxiliaryConfig()  # the step of an actor with auxiliary heads

    def __post_init__(self):
        if self.network is not None and self.init is not None:
            raise ValueError("a run starts from a new network or from a checkpoint (init), not both")
        if not self.trainingOpponents:
            raise ValueError("a run trains against at least one opponent")

    @property
    def evaluated(self) -> tuple[WeightedOpponent, ...]:
        """The opponents its evaluations play: the eval opponents, or else the training ones."""
        return self.evalOpponents or self.trainingOpponents

    @property
    def against(self) -> str:
        """The opponent in the run's name and record."""
        if self.opponentLabel is not None:
            return self.opponentLabel
        return self.trainingOpponents[0].spec if len(self.trainingOpponents) == 1 else MIX_LABEL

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
