from dataclasses import dataclass
from pathlib import Path

STOP = "stop"  # the flag's file, in the folder of the job it stops


@dataclass(frozen=True)
class StopFlag:
    """A request to end a job cleanly, done with what it produced: a file in
    the job's folder (a run's, a league's), so whatever runs the job, in
    whichever process, sees it without knowing who raised it. A PPO run looks
    after each evaluation, an imitation after each round, a league after each
    generation; the queue's `stop` raises it, and the runner lowers it once
    the job has ended."""

    folder: Path

    @property
    def path(self) -> Path:
        return self.folder / STOP

    @property
    def raised(self) -> bool:
        """Whether the job has been asked to stop."""
        return self.path.exists()

    def raiseFlag(self) -> None:
        self.folder.mkdir(parents=True, exist_ok=True)
        self.path.touch()

    def lower(self) -> None:
        self.path.unlink(missing_ok=True)

    @staticmethod
    def reason(decisions: int) -> str:
        """Why a job the flag stopped ended."""
        return f"stopped on request after {decisions:,} decisions"
