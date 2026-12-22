import subprocess
from dataclasses import dataclass

from whitechapel.research import repository
from whitechapel.research.contracts.applied import Applied
from whitechapel.research.contracts.unit import Unit
from whitechapel.research.research_config import ResearchConfig
from whitechapel.research.trainer.trainer import Trainer

SYNC = ("uv", "sync", "--all-packages", "--quiet")


@dataclass(frozen=True)
class LeagueApplier:
    """Puts the trainer's working copy at the decision's commit, brings its
    packages in line with it, starts the unit, and confirms the unit runs at
    that commit (doc/universal-trainer.md, "Applying"). `sync` brings the
    working copy's packages in line (tests hand in one that does nothing)."""

    config: ResearchConfig
    trainer: Trainer
    sync: tuple[str, ...] = SYNC

    def apply(self, unit: Unit, commit: str) -> Applied:
        checkout = self.config.trainerCheckout
        repository.checkout(checkout, commit)
        subprocess.run(self.sync, cwd=checkout, check=True)
        self.trainer.start(unit, commit)
        recorded = self.trainer.recordedCommit(unit)
        if recorded != commit:
            raise RuntimeError(f"{unit.label} runs at {recorded}, not {commit}")
        return Applied(unit, commit)
