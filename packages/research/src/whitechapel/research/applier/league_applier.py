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
    """Puts the research branch at the decision's commit with the changes the
    crew discarded reverted on top (so the branch is always what runs next),
    puts the trainer's working copy there, brings its packages in line, starts
    the unit, and confirms the unit runs at that commit (doc/research-loop.md). `sync` brings the
    working copy's packages in line (tests hand in one that does nothing)."""

    config: ResearchConfig
    trainer: Trainer
    sync: tuple[str, ...] = SYNC

    def apply(self, unit: Unit, commit: str, discarded: tuple[str, ...] = ()) -> Applied:
        commit = self._branchAt(commit, discarded)
        checkout = self.config.trainerCheckout
        repository.checkout(checkout, commit)
        subprocess.run(self.sync, cwd=checkout, check=True)
        self.trainer.start(unit, commit)
        recorded = self.trainer.recordedCommit(unit)
        if recorded != commit:
            raise RuntimeError(f"{unit.label} runs at {recorded}, not {commit}")
        return Applied(unit, commit)

    def _branchAt(self, commit: str, discarded: tuple[str, ...]) -> str:
        """The research branch reset to `commit`, each discarded change reverted
        on top, newest first; the branch's new head."""
        crew = self.config.crewCheckout
        repository.git(crew, "reset", "--hard", "--quiet", commit)
        for change in reversed(discarded):
            repository.revert(crew, change)
        return repository.head(crew)
