from dataclasses import dataclass
from typing import ClassVar

from whitechapel.core.option import option
from whitechapel.train.ppo_budget import BUDGET


@dataclass(frozen=True)
class PPOSchedule:
    """How long a PPO run trains and when it is measured (train/ppo_run.py): its
    `budget` of the learner's decisions, an evaluation every `evalEvery` of them
    (and one of the start network), and its `patience`: it stops once that many
    evaluations in a row show no gain beyond noise over the best so far
    (train/patience.py; 0: always the whole budget). A run config's and a league
    side's `[<side>.ppo]` table hold `eval-every` and `patience` next to PPO's
    settings (PPOConfig); the budget comes from the run config's `budget`
    (ppo_budget.py), or from the league's roles."""

    table: ClassVar[str] = "ppo"  # its table, PPOConfig's (side_options.py)

    budget: int = BUDGET  # set by the run (ppo_budget.py) or the league (its roles' budgets)
    evalEvery: int = option(default=50_000, helpText="decisions between evaluations: the points of the curve")
    # a run gains ~7 points beyond noise (400 games) or stops, within `patience` evaluations: 3 keeps a gain of
    # ~2.3 points an evaluation (a police main's 14 over 900k at 150k apart) and stops a flat one halfway
    patience: int = option(
        default=3,
        helpText="stop once this many evaluations in a row gain nothing beyond noise over the best "
        "(0: the whole budget)",
    )

    def __post_init__(self):
        if min(self.budget, self.patience, self.evalEvery) < 0:
            raise ValueError(f"a budget, a patience and the decisions between evaluations are 0 or more: {self}")
        if self.budget > 0 and self.evalEvery == 0:
            raise ValueError(f"a run with a budget is evaluated at least 1 decision apart: {self}")
