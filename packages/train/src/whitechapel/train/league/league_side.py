from dataclasses import dataclass

from whitechapel.core.option import option
from whitechapel.train.auxiliary_config import AuxiliaryConfig
from whitechapel.train.ppo_config import PPOConfig
from whitechapel.train.side_roles import SideRoles

MAIN_BUDGET = 150_000  # decisions per main's run: the main is what gets deployed, so it gets most of the training
EXPLOITER_BUDGET = 50_000  # decisions per exploiter's run


@dataclass(frozen=True)
class LeagueSide:
    """One side's table of a league (`[<side>]` in league.toml, one per side the
    game declares): its roles (teacher, pool), its benchmark, its budgets, its
    base network and its runs' PPO settings (`[<side>.ppo]`): the two sides of a
    game can need different ones (a long game with one outcome at its end wants
    larger batches than a short one), and the auxiliary step's
    (`[<side>.auxiliary]`), for an actor with auxiliary heads. The benchmark
    is what the side is measured against and never plays: the upper line of
    its bounds plot (Whitechapel's police: the cheater, which knows where Jack
    is); None for none. A budget of 0
    trains nothing: the side's runs, evaluations and snapshots go on, and its
    weights never change. Every learner of the side starts from its base network
    and every reset returns to it: the warm-up's, unless given here. `heads`
    turns the base network's auxiliary heads on or off (the side's actor table's
    `auxiliary`; doc/auxiliary-heads.md), the one change a base takes; None: as
    the base has them."""

    roles: SideRoles = SideRoles()
    ppo: PPOConfig = PPOConfig()
    auxiliary: AuxiliaryConfig = AuxiliaryConfig()
    heads: bool | None = None
    benchmark: str | None = option(
        default=None, helpText="what {side} is measured against and never plays (the bounds plot's upper line)"
    )
    mainBudget: int = option(
        default=MAIN_BUDGET, helpText="decisions per {side} main's training run, each generation (0: frozen)"
    )
    exploiterBudget: int = option(
        default=EXPLOITER_BUDGET,
        helpText="decisions per {side} exploiter's training run, each role and generation (0: frozen)",
    )
    base: str | None = option(default=None, helpText="{side}'s base network: the warm-up's (unless --curriculum)")

    def __post_init__(self):
        if self.mainBudget < 0 or self.exploiterBudget < 0:
            budgets = f"main {self.mainBudget}, exploiter {self.exploiterBudget}"
            raise ValueError(f"a budget is a number of decisions, 0 or more: {budgets}")
