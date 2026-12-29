import argparse
import logging
from dataclasses import replace
from pathlib import Path
from typing import Any

from thoth.agents.checkpoint import Checkpoint
from thoth.agents.paths import portable
from thoth.agents.spec import isCheckpoint
from thoth.core.config_arguments import parsedTable
from thoth.core.game import Game
from thoth.core.seats import populations
from thoth.core.side import Side
from thoth.research.checked_job import CheckedJob
from thoth.research.job_recipe import JobRecipe
from thoth.research.models import Job
from thoth.research.study_setup import StudySetup
from thoth.train import paths
from thoth.train.console import logToFile
from thoth.train.league import __main__ as league
from thoth.train.league.league_config import LeagueConfig
from thoth.train.league.registry import Registry

log = logging.getLogger(__name__)

PICK = "pick.txt"  # in a league's deploy folder: its picks in words

METHOD = "league"  # what a league job does, as a study shows it


class LeagueJobType:
    """A league job: a league config (`make league`'s), run whole as `make
    league` runs it, its generations, runs and matches in its own workers, in
    its folder leagues/<label>/ (its name), until it stalls: it has no set
    length. It declares its cost before it starts: one generation's budget,
    its roles' run budgets summed; and once it ends it is counted for the
    decisions its runs trained. Its agents are each population's pick
    (deploy/<side>.pt). The study's league constraints are laid over it
    (league_constraints.toml)."""

    constraintsFile = "league_constraints.toml"
    exampleFile = "league.toml"
    labelKey = "name"
    matchKeys: tuple[str, ...] = ()  # a league plays its own populations
    costUnit = " a generation"  # it runs until it stalls: what it spends is known once it ends

    def parsed(self, game: Game, table: dict[str, Any]) -> argparse.Namespace:
        """The league command's options its table stands for."""
        return parsedTable(league.commandParser(game), table)

    def config(self, setup: StudySetup, table: dict[str, Any]) -> LeagueConfig:
        """The league its table describes, in the study's folder."""
        args = self.parsed(setup.game, table)
        config = league.leagueConfigOf(setup.game, args)
        if args.generations:
            length = f"not {args.generations} generations"
            raise ValueError(f"league {config.name}: a league job runs until it stalls, {length}")
        return replace(config, location=self.folder(setup, config.name))

    def checked(self, setup: StudySetup, table: dict[str, Any]) -> CheckedJob:
        config = self.config(setup, table)
        league.checkBases(setup.game, config)
        return CheckedJob(config.name, self.generationCost(setup, config))

    def generationCost(self, setup: StudySetup, config: LeagueConfig) -> int:
        """One generation's budget: each population's main's run and its exploiters'."""
        exploiters = int(config.mainExploiters) + int(config.leagueExploiters)
        sides = [config.side(side) for side in populations(setup.game)]
        return sum(side.mainBudget + exploiters * side.exploiterBudget for side in sides)

    def recipe(self, setup: StudySetup, job: Job) -> JobRecipe:
        """A league, from each population's base that is a checkpoint."""
        config = self.config(setup, job.table)
        bases = [config.side(side).base for side in populations(setup.game)]
        return JobRecipe(METHOD, tuple(base for base in bases if base is not None and isCheckpoint(base)))

    def folder(self, setup: StudySetup, label: str) -> Path:
        return setup.leaguesFolder / label

    def execute(self, setup: StudySetup, job: Job) -> None:
        config = self.config(setup, job.table)
        league.checkBases(setup.game, config)
        with logToFile(config.folder / "league.log"):
            league.runGenerations(setup.game, config, 0)

    def decisions(self, setup: StudySetup, job: Job) -> int:
        """The decisions its runs trained, as their last checkpoints record them."""
        registry = paths.registryPath(self.config(setup, job.table).folder)
        if not registry.exists():
            return 0
        with Registry(registry) as records:
            trained = [run.path for run in records.generations.responses() if run.path is not None]
        return sum(Checkpoint.load(path).meta["decisions"] for path in trained)

    def generationsDone(self, config: LeagueConfig) -> int:
        registry = paths.registryPath(config.folder)
        if not registry.exists():
            return 0
        with Registry(registry) as records:
            return len(records.generations.all(finishedOnly=True))

    def agents(self, setup: StudySetup, job: Job) -> list[tuple[Side, str]]:
        """Each population's pick, where it has one."""
        config = self.config(setup, job.table)
        picks = [(side, config.deployFolder / f"{side.value}.pt") for side in populations(setup.game)]
        return [(side, portable(pick)) for side, pick in picks if pick.exists()]

    def brief(self, setup: StudySetup, job: Job) -> list[str]:
        """Its generations done and its picks."""
        config = self.config(setup, job.table)
        pick = config.deployFolder / PICK
        done = self.generationsDone(config)
        lines = [f"generations: {done} done (it runs until it stalls); its folder: {portable(config.folder)}"]
        return lines + (pick.read_text().splitlines() if pick.exists() else ["no pick yet"])
