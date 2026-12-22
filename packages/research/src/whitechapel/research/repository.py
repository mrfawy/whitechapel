"""The git operations the research loop needs, on a working copy at `path`:
every change is a commit, every unit runs at one."""

import subprocess
from pathlib import Path


def git(path: Path, *arguments: str) -> str:
    """A git command in `path`; its output, stripped. CalledProcessError when it fails."""
    done = subprocess.run(["git", "-C", str(path), *arguments], capture_output=True, text=True, check=True)
    return done.stdout.strip()


def head(path: Path) -> str:
    """The commit `path` is at."""
    return git(path, "rev-parse", "HEAD")


def exists(path: Path, commit: str) -> bool:
    """Whether `commit` is a commit of the repository."""
    done = subprocess.run(["git", "-C", str(path), "cat-file", "-e", f"{commit}^{{commit}}"], capture_output=True)
    return done.returncode == 0


def changedFiles(path: Path, base: str, commit: str) -> list[str]:
    """The files `commit` changes since `base`."""
    listed = git(path, "diff", "--name-only", base, commit)
    return [line for line in listed.splitlines() if line]


def fileAt(path: Path, commit: str, file: str) -> str | None:
    """A file's text at `commit` (None: it isn't there)."""
    done = subprocess.run(["git", "-C", str(path), "show", f"{commit}:{file}"], capture_output=True, text=True)
    return done.stdout if done.returncode == 0 else None


def checkout(path: Path, commit: str) -> None:
    """`path` at `commit`, detached: where a unit runs."""
    git(path, "checkout", "--quiet", "--detach", commit)


def revert(path: Path, commit: str) -> None:
    """Takes `commit` out of the branch at `path` with a revert commit; when it
    conflicts, the revert is aborted and CalledProcessError raised."""
    try:
        git(path, "revert", "--no-edit", commit)
    except subprocess.CalledProcessError:
        git(path, "revert", "--abort")
        raise
