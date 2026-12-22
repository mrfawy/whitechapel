import shlex
import subprocess
import tempfile
import tomllib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from whitechapel.research import repository
from whitechapel.research.contracts.gate_result import GateResult
from whitechapel.research.research_config import ResearchConfig

SECONDS = 60.0  # in a minute
OUTPUT_TAIL = 1_500  # characters of a failed check's output in the reason


@dataclass(frozen=True)
class RepositoryGate:
    """The one check every change passes before it trains (doc/universal-trainer.md,
    "Gate"), on what the commit changes since the code the trainer runs:
    - no file of the harness touched, and no fixed key of the league's config
      (its populations' fixed opponents and benchmarks, how a generation is judged);
    - a change to the game's rewards comes with a change to their tests (which
      hold the shaping rules: potential-based, 0 where play ends, a lost game
      negative), and those run with the others;
    - the repository's checks pass (lint and the tests) on a checkout of the commit."""

    config: ResearchConfig

    def check(self, commit: str) -> GateResult:
        crew = self.config.crewCheckout
        if not repository.exists(crew, commit):
            return GateResult(commit, accepted=False, reason=f"{commit} is no commit of the research branch")
        base = repository.head(self.config.trainerCheckout)
        changed = repository.changedFiles(crew, base, commit)
        reason = self._harness(changed) or self._fixedKeys(crew, base, commit) or self._shaping(changed)
        if reason is None:
            reason = self._checks(crew, commit)
        return GateResult(commit, accepted=reason is None, reason=reason or "")

    def _harness(self, changed: list[str]) -> str | None:
        touched = [f for f in changed if any(f.startswith(path) for path in self.config.harness)]
        return f"it changes the harness: {', '.join(touched)}" if touched else None

    def _fixedKeys(self, crew: Path, base: str, commit: str) -> str | None:
        before = _keys(repository.fileAt(crew, base, self.config.leagueConfig), self.config.fixedKeys)
        after = _keys(repository.fileAt(crew, commit, self.config.leagueConfig), self.config.fixedKeys)
        moved = sorted(key for key in before.keys() | after.keys() if before.get(key) != after.get(key))
        return f"it changes the league's fixed keys: {', '.join(moved)}" if moved else None

    def _shaping(self, changed: list[str]) -> str | None:
        rewards = [f for f in changed if any(f.startswith(path) for path in self.config.shapingPaths)]
        tested = any(f.startswith(self.config.shapingTests) for f in changed)
        if rewards and not tested:
            return f"it changes the rewards ({', '.join(rewards)}) without a test of the shaping rules"
        return None

    def _checks(self, crew: Path, commit: str) -> str | None:
        """The repository's checks on a scratch checkout of the commit; the first failure's output."""
        with tempfile.TemporaryDirectory(prefix="gate-") as scratch:
            checkout = Path(scratch) / "commit"
            repository.git(crew, "worktree", "add", "--quiet", "--detach", str(checkout), commit)
            try:
                return next((r for c in self.config.gateCommands if (r := self._run(checkout, c)) is not None), None)
            finally:
                repository.git(crew, "worktree", "remove", "--force", str(checkout))

    def _run(self, checkout: Path, command: str) -> str | None:
        try:
            done = subprocess.run(
                shlex.split(command), cwd=checkout, capture_output=True, text=True,
                timeout=self.config.gateMinutes * SECONDS, check=False,
            )  # fmt: skip
        except subprocess.TimeoutExpired:
            return f"{command} ran past {self.config.gateMinutes:g} minutes"
        if done.returncode != 0:
            return f"{command} failed: {(done.stdout + done.stderr)[-OUTPUT_TAIL:]}"
        return None


def _keys(text: str | None, keys: tuple[str, ...]) -> dict[str, Any]:
    """The fixed keys of a config's tables, at any depth, by their dotted names."""
    found: dict[str, Any] = {}
    stack: list[tuple[str, dict[str, Any]]] = [("", tomllib.loads(text or ""))]
    while stack:
        prefix, table = stack.pop()
        for key, value in table.items():
            if isinstance(value, dict):
                stack.append((f"{prefix}{key}.", value))
            elif key in keys:
                found[f"{prefix}{key}"] = value
    return found
