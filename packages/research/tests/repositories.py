"""A scratch git repository with the research loop's two working copies, for the tests that need git."""

import subprocess
from pathlib import Path

from whitechapel.research.research_config import ResearchConfig

SHAPING, SHAPING_TESTS = "packages/env/src/whitechapel/env/rl/shaping/", "packages/env/tests/rl/"
LEAGUE_CONFIG = 'game = "toy"\n[player.runner]\npool = ["greedy"]\nmain-budget = 100\n'


def git(path: Path, *arguments: str) -> str:
    done = subprocess.run(["git", "-C", str(path), *arguments], capture_output=True, text=True, check=True)
    return done.stdout.strip()


def commitFiles(path: Path, files: dict[str, str], message: str) -> str:
    """The files written and committed in `path`; the new commit."""
    for name, text in files.items():
        (path / name).parent.mkdir(parents=True, exist_ok=True)
        (path / name).write_text(text)
    git(path, "add", "-A")
    git(path, "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-q", "-m", message)
    return git(path, "rev-parse", "HEAD")


def studyRepository(root: Path, **config) -> ResearchConfig:
    """A repository at `root` (the working directory) with a league config, and
    the study's working copies made from it."""
    root.mkdir(parents=True, exist_ok=True)
    git(root, "init", "-q", "-b", "main")
    commitFiles(root, {"league.toml": LEAGUE_CONFIG, "Makefile": "all:\n", ".gitignore": "training/\n"}, "start")
    study = ResearchConfig(
        study="s", league="l1", leagueConfig="league.toml", gateCommands=("true",), shapingPaths=(SHAPING,),
        shapingTests=SHAPING_TESTS, **config,
    )  # fmt: skip
    git(root, "branch", study.branch)
    git(root, "worktree", "add", "-q", str(study.crewCheckout), study.branch)
    git(root, "worktree", "add", "-q", "--detach", str(study.trainerCheckout), study.branch)
    return study
