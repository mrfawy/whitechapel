import secrets
from dataclasses import dataclass, fields, is_dataclass
from enum import Enum
from typing import Any

from whitechapel.agents.networks import NetworkSpec
from whitechapel.core.metrics import WIN
from whitechapel.core.option import option
from whitechapel.core.reward_settings import RewardSettings
from whitechapel.core.side import Side
from whitechapel.train.auxiliary_config import AuxiliaryConfig
from whitechapel.train.imitate_config import ImitateConfig
from whitechapel.train.objective import Objective
from whitechapel.train.ppo_config import PPOConfig
from whitechapel.train.ppo_schedule import PPOSchedule
from whitechapel.train.weighted_opponent import WeightedOpponent

MIX_LABEL = "mix"  # several training opponents, in the run's name
FRESH_SEEDS = 1_000_000_000  # a run without a seed draws one below this


def freshSeed() -> int:
    """A new run's seed, drawn when none is given: each such run plays games of its own."""
    return secrets.randbelow(FRESH_SEEDS)


@dataclass(frozen=True)
class TrainConfig:
    """One training run, the run definition every tool hands the trainer
    (train/train.py): who learns and by which objective (ppo: play and learn;
    imitate: copy a teacher), against whom, how long, how it is evaluated and
    against whom, and the network it starts from. The game comes with the
    run's TrainRequest; the episode and the metric are the game's
    (`Game.episodes`, `Game.metrics`), and so are the rewards (`Game.rewardsFor`).
    The fields made with `option` are the training command's top-level options
    (core/config_options.py); the side's own settings (`start`, its rewards,
    `ppo` and `schedule`, `imitate`, `auxiliary`, its network) come from its
    table of the run config (train/run_side.py).

    The opponents are specs (WeightedOpponent), which the trainer makes into
    policies in the run's process: it trains against `trainingOpponents`, one
    drawn per game by weight (an imitation's teacher plays them in turn), and
    evaluates against `evalOpponents` (the training opponents when empty),
    each one's exact share of `evalGames` by weight
    (train/evaluation_matches.py). Without a seed, a run draws a fresh one,
    kept in its record; its evaluation games come from it too."""

    side: Side  # the learner
    objective: Objective = option(
        default=Objective.ppo, helpText="how the run changes the side's network: ppo (play and learn) or imitate"
    )
    trainingOpponents: tuple[WeightedOpponent, ...] = (WeightedOpponent("random"),)
    evalOpponents: tuple[WeightedOpponent, ...] = ()  # empty: the training opponents
    # the opponent in the run's name and record: "league-mix" or "main" in the
    # league; None: the training opponent's spec (or "mix" for several)
    opponentLabel: str | None = None
    runLabel: str = option(default="", helpText="the start of the run's name: what the run is for")
    episode: str | None = None  # None: the game's shortest (a PPO run's) or its whole game (an imitation's)
    metric: str = WIN
    envs: int = option(default=7, helpText="worker processes the run trains in (its evaluations too, by default)")
    evalWorkers: int | None = option(
        default=None, helpText="worker processes an evaluation plays its games in (left out: envs)"
    )
    evalGames: int = option(
        default=100, helpText="games an evaluation plays, shared among the eval opponents by weight in whole games"
    )
    seed: int = option(
        factory=freshSeed, helpText="the run's seed: its training and evaluation games (left out: a fresh one)"
    )
    fixedSeed: int | None = option(default=None, helpText="a pipeline check: replay this one game every episode")
    telemetry: bool = option(
        default=True,
        helpText="trace every evaluation's games: traces/eval-<decisions>.{games,decisions}.parquet (doc/telemetry.md)",
    )
    rewards: RewardSettings | None = None  # None: the game's defaults
    network: NetworkSpec | None = None  # a new network of this spec (None: NetworkSpec's defaults) ...
    start: str | None = None  # ... or this checkpoint's network and weights (its shape wins)
    ppo: PPOConfig = PPOConfig()
    schedule: PPOSchedule = PPOSchedule()  # a PPO run's budget, evaluations and patience
    imitate: ImitateConfig = ImitateConfig()  # what an imitation copies
    auxiliary: AuxiliaryConfig = AuxiliaryConfig()  # the step of an actor with auxiliary heads

    def __post_init__(self):
        if self.network is not None and self.start is not None:
            raise ValueError("a run starts from a new network or from a checkpoint (start), not both")
        if not self.trainingOpponents:
            raise ValueError("a run trains against at least one opponent")
        if self.objective == Objective.imitate:
            self._checkImitation()

    def _checkImitation(self) -> None:
        """An imitation has a teacher, which plays the training opponents in turn: no weights."""
        if self.imitate.teacher is None:
            raise ValueError(f"an imitate run copies a teacher: set teacher in the [{self.side.value}.imitate] table")
        if len({opponent.weight for opponent in self.trainingOpponents}) > 1:
            raise ValueError("an imitate run's teacher plays its training opponents in turn: give them no weights")

    @property
    def evaluated(self) -> tuple[WeightedOpponent, ...]:
        """The opponents its evaluations play: the eval opponents, or else the training ones."""
        return self.evalOpponents or self.trainingOpponents

    @property
    def evaluationWorkers(self) -> int:
        """The worker processes its evaluations play in: `evalWorkers`, or else the run's `envs`."""
        return self.envs if self.evalWorkers is None else self.evalWorkers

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
