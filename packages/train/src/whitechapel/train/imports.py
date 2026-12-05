"""Imported networks (doc/rl-review.md R6.3, R6.6): checkpoints from earlier
runs or leagues, usually an earlier league's deployment picks. A league plays
them as fixed opponents, and its warm-up copies them as teachers."""

from pathlib import Path

from whitechapel.agents.checkpoint import Checkpoint
from whitechapel.agents.paths import checkpointPath
from whitechapel.core.game import Game
from whitechapel.core.side import Side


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
    return importName(spec) if spec.endswith(".pt") else spec


def importsBySide(game: Game, specs: list[str]) -> dict[Side, list[str]]:
    """The imports, by the side of `game` each checkpoint plays."""
    bySide: dict[Side, list[str]] = {side: [] for side in game.sides}
    for spec in specs:
        bySide[game.side(Checkpoint.load(checkpointPath(spec)).side)].append(spec)
    return bySide
