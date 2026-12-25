import subprocess
from dataclasses import dataclass

from thoth.research import paths

UNKNOWN = "unknown"  # the commit where neither git nor a pushed commit tells it


@dataclass(frozen=True)
class GitCommit:
    """The code a job is added on: git's HEAD, and whether the tree had
    changes. On the training machine, which has the code without git, the
    commit `make remote-push` sent (.pushed-commit at the root)."""

    commit: str
    dirty: bool

    @classmethod
    def current(cls) -> "GitCommit":
        try:
            head = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True)
            status = subprocess.run(["git", "status", "--porcelain"], capture_output=True, text=True, check=True)
        except (OSError, subprocess.CalledProcessError):
            return cls.pushed()
        return cls(head.stdout.strip(), bool(status.stdout.strip()))

    @classmethod
    def pushed(cls) -> "GitCommit":
        """The commit `make remote-push` wrote: its hash, then "dirty" when the tree had changes."""
        if not paths.PUSHED_COMMIT.exists():
            return cls(UNKNOWN, dirty=False)
        commit, *dirty = paths.PUSHED_COMMIT.read_text().split()
        return cls(commit, bool(dirty))
