from dataclasses import dataclass

from thoth.core.option import option
from thoth.train.ppo_budget import BUDGET
from thoth.train.ppo_schedule import PPOSchedule
from thoth.train.train_config import TrainConfig


@dataclass(frozen=True)
class RunLength:
    """Every run's length in a study (a harness's `[run]` table), the same for
    all of them, so slow learners can show themselves and results compare:
    counted in decisions, they compare across machines too. The queue refuses
    a run whose config says otherwise."""

    budget: int = option(default=BUDGET, helpText="every run's budget, in learner decisions")
    patience: int = option(
        default=PPOSchedule.patience, helpText="every run's patience, in evaluations without a gain beyond noise"
    )
    evalEvery: int = option(default=PPOSchedule.evalEvery, helpText="every run's decisions between evaluations")
    evalGames: int = option(default=TrainConfig.evalGames, helpText="every run's games an evaluation")

    def differences(self, config: TrainConfig) -> list[str]:
        """The length keys `config` sets otherwise, each with both values."""
        side = config.side.value
        given = {
            f"[{side}.ppo] budget": (config.schedule.budget, self.budget),
            f"[{side}.ppo] patience": (config.schedule.patience, self.patience),
            f"[{side}.ppo] eval-every": (config.schedule.evalEvery, self.evalEvery),
            "eval-games": (config.evalGames, self.evalGames),
        }
        return [f"{key} is {value:,}, not {fixed:,}" for key, (value, fixed) in given.items() if value != fixed]
