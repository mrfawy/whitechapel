from dataclasses import dataclass

from thoth.agents.networks import NetworkSpec
from thoth.core.option import option
from thoth.core.reward_settings import RewardSettings
from thoth.train.auxiliary_config import AuxiliaryConfig
from thoth.train.ppo_config import PPOConfig
from thoth.train.ppo_schedule import PPOSchedule
from thoth.train.side_roles import SideRoles

MAIN_BUDGET = 150_000  # decisions per main's run: the main is what gets deployed, so it gets most of the training
EXPLOITER_BUDGET = 50_000  # decisions per exploiter's run
NEW_BASE = "new"  # a base that is a new network of the side's shape, not a checkpoint


@dataclass(frozen=True)
class LeagueSide:
    """One side's table of a league (`[<side>]` in league.toml, one per side the
    game declares), its sub-tables named as a run config's side's: its pool,
    its benchmark, its budgets, its base, its runs' rewards
    (`[<side>.rewards]`, the game's for the side), their PPO settings
    (`[<side>.ppo]`): the two sides of a game can need different ones (a long
    game with one outcome at its end wants larger batches than a short one),
    and the auxiliary step's (`[<side>.auxiliary]`), for an actor with auxiliary
    heads. The benchmark
    is what the side is measured against and never plays: the upper line of
    its ratings plot (Whitechapel's police: the cheater, which knows where Jack
    is); None for none. A budget of 0
    trains nothing: the side's runs, evaluations and snapshots go on, and its
    weights never change.

    Every learner of the side starts from its `base` and every reset returns
    to it: a checkpoint (an earlier league's pick, or an imitate run's network),
    taken with its shape, or NEW_BASE, a new network of `network`'s shape (the
    side's actor and critic tables). A league names every side's base: there
    is no default, since where a side starts is the league's first choice.
    `heads` turns a checkpoint's auxiliary heads on or off (the side's actor
    table's `auxiliary`), the one change a checkpoint takes; None: as it has them."""

    roles: SideRoles = SideRoles()
    rewards: RewardSettings | None = None  # None: the game's
    ppo: PPOConfig = PPOConfig()
    schedule: PPOSchedule = PPOSchedule()  # its runs' eval-every; their budgets are the roles', in full
    auxiliary: AuxiliaryConfig = AuxiliaryConfig()
    network: NetworkSpec = NetworkSpec()  # a new base's shape
    heads: bool | None = None
    benchmark: str | None = option(
        default=None, helpText="what {side} is measured against and never plays (the ratings plot's upper line)"
    )
    mainBudget: int = option(
        default=MAIN_BUDGET, helpText="decisions per {side} main's training run, each generation (0: frozen)"
    )
    exploiterBudget: int = option(
        default=EXPLOITER_BUDGET,
        helpText="decisions per {side} exploiter's training run, each role and generation (0: frozen)",
    )
    base: str | None = option(
        default=None,
        helpText=f"where every {{side}} learner starts: a checkpoint, or {NEW_BASE} "
        "(a new network of its actor's and critic's shape); every league names it",
    )

    def __post_init__(self):
        if self.schedule.patience:
            # a learner trains a fixed stretch between two snapshots, as AlphaStar's: a plateau in one
            # run is not the league's, which stops as a whole once it stalls
            raise ValueError(f"a league run trains its role's whole budget: no patience ({self.schedule})")
        if self.mainBudget < 0 or self.exploiterBudget < 0:
            budgets = f"main {self.mainBudget}, exploiter {self.exploiterBudget}"
            raise ValueError(f"a budget is a number of decisions, 0 or more: {budgets}")
