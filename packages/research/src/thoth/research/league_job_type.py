import argparse
import logging
from dataclasses import replace
from pathlib import Path
from typing import Any

from thoth.agents.paths import portable
from thoth.core.config_arguments import parsedTable
from thoth.core.game import Game
from thoth.core.seats import populations
from thoth.core.side import Side
from thoth.research.checked_job import CheckedJob
from thoth.research.models import Job
from thoth.research.study_setup import StudySetup
from thoth.train import paths
from thoth.train.benchmark.benchmark_ruler import BenchmarkRuler
from thoth.train.benchmark.showdown import Showdown
from thoth.train.console import logToFile
from thoth.train.league import __main__ as league
from thoth.train.league.league_config import LeagueConfig
from thoth.train.league.registry import Registry

log = logging.getLogger(__name__)

PICK = "pick.txt"  # in a league's deploy folder: its picks in words


class LeagueJobType:
    """A league job: a league config (`make league`'s), run whole as `make
    league` runs it, its generations, runs and matches in its own workers, in
    its folder leagues/<label>/ (its name). It declares its cost before it
    starts: its generations times one generation's budget, its roles' run
    budgets summed; and it is counted so once it ends, for the generations it
    finished. Its agents are each population's pick (deploy/<side>.pt);
    once they are judged, they go to the benchmark's showdown as challenger
    candidates, the league's name in the record if the slots change. The
    study's league constraints are laid over it (league_constraints.toml)."""

    constraintsFile = "league_constraints.toml"

    def parsed(self, game: Game, table: dict[str, Any]) -> argparse.Namespace:
        """The league command's options its table stands for."""
        return parsedTable(league.commandParser(game), table)

    def config(self, setup: StudySetup, table: dict[str, Any]) -> tuple[LeagueConfig, int]:
        """The league its table describes, in the study's folder, and its generations."""
        args = self.parsed(setup.game, table)
        config = league.leagueConfigOf(setup.game, args)
        if args.generations == 0:
            raise ValueError(f"league {config.name}: a league job runs a set number of generations, not forever")
        return replace(config, location=self.folder(setup, config.name)), args.generations

    def checked(self, setup: StudySetup, table: dict[str, Any]) -> CheckedJob:
        config, generations = self.config(setup, table)
        league.checkBases(setup.game, config)
        return CheckedJob(config.name, generations * self.generationCost(setup, config))

    def generationCost(self, setup: StudySetup, config: LeagueConfig) -> int:
        """One generation's budget: each population's main's run and its exploiters'."""
        exploiters = int(config.mainExploiters) + int(config.leagueExploiters)
        sides = [config.side(side) for side in populations(setup.game)]
        return sum(side.mainBudget + exploiters * side.exploiterBudget for side in sides)

    def folder(self, setup: StudySetup, label: str) -> Path:
        return setup.leaguesFolder / label

    def execute(self, setup: StudySetup, job: Job) -> None:
        config, generations = self.config(setup, job.table)
        league.checkBases(setup.game, config)
        with logToFile(config.folder / "league.log"):
            league.runGenerations(setup.game, config, generations)

    def decisions(self, setup: StudySetup, job: Job) -> int:
        config, _ = self.config(setup, job.table)
        return self.generationsDone(config) * self.generationCost(setup, config)

    def generationsDone(self, config: LeagueConfig) -> int:
        registry = paths.registryPath(config.folder)
        if not registry.exists():
            return 0
        with Registry(registry) as records:
            return len(records.generations.all(finishedOnly=True))

    def agents(self, setup: StudySetup, job: Job) -> list[tuple[Side, str]]:
        """Each population's pick, where it has one."""
        config, _ = self.config(setup, job.table)
        picks = [(side, config.deployFolder / f"{side.value}.pt") for side in populations(setup.game)]
        return [(side, portable(pick)) for side, pick in picks if pick.exists()]

    def afterJudged(self, setup: StudySetup, job: Job, ruler: BenchmarkRuler) -> None:
        """Its picks promoted: the showdown for the benchmark's challenger
        slots, with them as candidates, appended to its log if the slots change."""
        showdown = Showdown(ruler)
        pools = showdown.pools(self.agents(setup, job))
        place = showdown.promote(pools, job.label)
        outcome = "the slots unchanged" if place is None else f"appended as record {place} of the benchmark's log"
        lines = [line for pool in pools for line in pool.lines()]
        log.info("\n".join([f"{job.label}: its picks in the benchmark's showdown, {outcome}", *lines]))

    def brief(self, setup: StudySetup, job: Job) -> list[str]:
        """Its generations done and its picks."""
        config, generations = self.config(setup, job.table)
        pick = config.deployFolder / PICK
        lines = [f"generations: {self.generationsDone(config)} of {generations}; its folder: {portable(config.folder)}"]
        return lines + (pick.read_text().splitlines() if pick.exists() else ["no pick yet"])
