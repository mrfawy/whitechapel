import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

from whitechapel.research import repository
from whitechapel.research.contracts.trainer_state import TrainerState
from whitechapel.research.contracts.trainer_status import TrainerStatus
from whitechapel.research.contracts.unit import Unit
from whitechapel.research.contracts.unit_kind import UnitKind
from whitechapel.research.research_config import ResearchConfig
from whitechapel.research.trainer.unit_runner import SEPARATOR

LEAGUE = ("uv", "run", "--all-packages", "python", "-m", "whitechapel.train.league")
LOG_TAIL = 1_000  # characters of a failed unit's log in its reason


@dataclass(frozen=True)
class LocalTrainer:
    """Runs a unit as the league's own command on this machine (for now the
    training machine itself), in the trainer's working copy, detached: a warm-up
    round (--warm-up-round), or a generation (the league's --generations up to
    it; the first one finishes the warm-up first). Each unit's log, commit and
    exit code are in the study's folder (units/), so a restarted loop finds it.
    `league` is the league's command (tests hand in a stand-in)."""

    config: ResearchConfig
    league: tuple[str, ...] = LEAGUE

    def start(self, unit: Unit, commit: str) -> None:
        folder = self._folder(unit)
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "commit").write_text(repository.head(self.config.trainerCheckout) + "\n")
        (folder / "exit").unlink(missing_ok=True)
        runner = [sys.executable, "-m", "whitechapel.research.trainer.unit_runner", str((folder / "exit").resolve())]
        for command in self._commands(unit):
            runner += [SEPARATOR, *command]
        with (folder / "unit.log").open("a") as log:
            subprocess.Popen(  # not waited for: the unit outlives this process, polled by its exit file
                runner, cwd=self.config.trainerCheckout, stdout=log, stderr=subprocess.STDOUT, start_new_session=True
            )

    def status(self, unit: Unit) -> TrainerStatus:
        exitFile = self._folder(unit) / "exit"
        if not exitFile.exists():
            return TrainerStatus(TrainerState.running)
        if exitFile.read_text().strip() == "0":
            return TrainerStatus(TrainerState.done)
        log = (self._folder(unit) / "unit.log").read_text()[-LOG_TAIL:]
        return TrainerStatus(TrainerState.failed, f"exit {exitFile.read_text().strip()}: {log}")

    def recordedCommit(self, unit: Unit) -> str | None:
        path = self._folder(unit) / "commit"
        return path.read_text().strip() if path.exists() else None

    def _commands(self, unit: Unit) -> list[list[str]]:
        """The league's commands that make the unit."""
        league = [*self.league, "--config", str(Path(self.config.leagueConfig)), "--name", self.config.league]
        warmUp = ["--curriculum", self.config.curriculum] if self.config.curriculum else []
        if unit.kind == UnitKind.warmupRound:
            return [[*league, *warmUp, "--warm-up-round"]]
        finish = [[*league, *warmUp, "--warm-up-finish"]] if warmUp and unit.number == 1 else []
        return [*finish, [*league, *warmUp, "--generations", str(unit.number)]]

    def _folder(self, unit: Unit) -> Path:
        return (self.config.folder / "units" / f"{unit.league}-{unit.kind.value}-{unit.number}").resolve()
