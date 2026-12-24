from dataclasses import dataclass
from typing import ClassVar

from whitechapel.core.option import option

BUDGET = 300_000  # a PPO run's decisions, unless its config says


@dataclass(frozen=True)
class PPOBudget:
    """A run config's PPO budget (`[<side>.ppo] budget`), beside the schedule it
    fills (ppo_schedule.py). A league's runs take theirs from its roles
    (`main-budget`, `exploiter-budget`) instead: a league side has no such key."""

    table: ClassVar[str] = "ppo"  # its table, PPOConfig's (side_options.py)

    budget: int = option(default=BUDGET, helpText="the budget, in learner decisions (0: evaluate the start only)")
