"""Checkpoints from earlier runs or leagues in a config's roles (doc/rl-review.md
R6.3, R6.6), usually an earlier league's deployment picks: a side's pool, its
teacher or its benchmark. Their names in logs, standings and the warm-up."""

from pathlib import Path

from whitechapel.agents.spec import isCheckpoint


def importName(path: str | Path) -> str:
    """An imported checkpoint's name: its league and side for a deployment pick
    (…/<league>/deploy/<side>.pt), its run folder (…/<run>/best.pt), or its file
    name."""
    path = Path(path)
    if path.parent.name == "deploy":
        return f"import-{path.parent.parent.name}-{path.stem}"
    return "import-" + (path.parent.name if path.stem in ("best", "last") else path.stem)


def playerName(spec: str) -> str:
    """A player's name for logs and verdicts: a bot's name, or an import's."""
    return importName(spec) if isCheckpoint(spec) else spec
