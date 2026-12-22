from dataclasses import dataclass

from whitechapel.core.option import option
from whitechapel.train.population_roles import PopulationRoles
from whitechapel.train.ppo_config import PPOConfig

MAIN_BUDGET = 150_000  # decisions per main's run: the main is what gets deployed, so it gets most of the training
EXPLOITER_BUDGET = 50_000  # decisions per exploiter's run


@dataclass(frozen=True)
class LeaguePopulation:
    """One population's table of a league (`[player.<seat>]` or `[player]` in
    league.toml, one per population the game has, core/population.py): its
    roles (teacher, pool), its benchmark, its budgets, its base network and its
    runs' PPO settings (`[player.<seat>.ppo]`): a game's populations can need
    different ones (a long game with one outcome at its end wants larger batches
    than a short one). The benchmark is what the population is measured against
    and never plays: the upper line of its bounds plot (Whitechapel's police:
    the cheater, which knows where Jack is); None for none. A budget of 0 trains
    nothing: the population's runs, evaluations and snapshots go on, and its
    weights never change. Every learner of the population starts from its base
    network and every reset returns to it: the warm-up's, unless given here."""

    roles: PopulationRoles = PopulationRoles()
    ppo: PPOConfig = PPOConfig()
    benchmark: str | None = option(
        default=None, helpText="what {population} is measured against and never plays (the bounds plot's upper line)"
    )
    mainBudget: int = option(
        default=MAIN_BUDGET, helpText="decisions per {population} main's training run, each generation (0: frozen)"
    )
    exploiterBudget: int = option(
        default=EXPLOITER_BUDGET,
        helpText="decisions per {population} exploiter's training run, each role and generation (0: frozen)",
    )
    base: str | None = option(default=None, helpText="{population}'s base network: the warm-up's (unless --curriculum)")

    def __post_init__(self):
        if self.mainBudget < 0 or self.exploiterBudget < 0:
            budgets = f"main {self.mainBudget}, exploiter {self.exploiterBudget}"
            raise ValueError(f"a budget is a number of decisions, 0 or more: {budgets}")
