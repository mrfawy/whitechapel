"""The league the outer loop starts: each population's side takes its kept
best's recipe as its settings (the sub-tables of its side's table, which a
run config and a league config name alike) and its kept best as its base;
its pool is the benchmark's members of its population, its run budgets and
its generations the harness's, every run evaluated on the harness's games."""

from typing import Any

from thoth.core.seats import populations, rivalOf
from thoth.research.models import Attempt
from thoth.research.study_setup import StudySetup

SETTINGS = ("ppo", "rewards", "auxiliary", "actor", "critic")  # a side's sub-tables a league takes from a recipe
RUN_ONLY = ("budget",)  # a run's keys of them a league's side hasn't got: the roles' budgets are its own
TOP_SETTINGS = ("rewards", "envs")  # the recipe's top-level keys a league takes too


def leagueTable(setup: StudySetup, name: str, keptBest: dict[str, Attempt]) -> dict[str, Any]:
    """League `name`'s config table, from each population's kept best (by side value)."""
    game, rules = setup.game, setup.harness.league
    first = keptBest[populations(game)[0].value].job.table
    table: dict[str, Any] = {key: first[key] for key in TOP_SETTINGS if key in first}
    table |= {
        "game": game.name,
        "name": name,
        "generations": rules.generations,
        "train-eval": setup.harness.run.evalGames,
    }
    for side in populations(game):
        best = keptBest[side.value]
        settings = {
            key: _withoutRunKeys(value) for key, value in best.job.table.get(side.value, {}).items() if key in SETTINGS
        }
        pool = setup.benchmark.pool(game, rivalOf(game, side))
        table[side.value] = settings | {
            "base": best.agent,
            "pool": [member.text for member in pool],
            "main-budget": rules.mainBudget,
            "exploiter-budget": rules.exploiterBudget,
        }
    return table


def _withoutRunKeys(settings: Any) -> Any:
    """A side's sub-table without the keys only a run has."""
    if not isinstance(settings, dict):
        return settings
    return {key: value for key, value in settings.items() if key not in RUN_ONLY}
