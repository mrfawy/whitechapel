from dataclasses import dataclass

from thoth.core.option import option
from thoth.train.league.league_side import EXPLOITER_BUDGET, MAIN_BUDGET


@dataclass(frozen=True)
class LeagueRules:
    """When the outer loop starts a league, and how long it runs (a harness's
    `[league]` table): once a population's kept best has gone `after`
    attempts without an improvement, a league of `generations` generations,
    each role's runs of its budget."""

    after: int = option(
        default=5, helpText="attempts of a population without a kept improvement before the outer loop adds a league"
    )
    generations: int = option(default=3, helpText="the generations of a league the outer loop adds")
    mainBudget: int = option(default=MAIN_BUDGET, helpText="its mains' run budget, in decisions")
    exploiterBudget: int = option(default=EXPLOITER_BUDGET, helpText="its exploiters' run budget, in decisions")
