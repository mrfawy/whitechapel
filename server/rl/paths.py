"""Where things are on disk, for the game's learning code: the server/ folder,
the repository, and checkpoint paths as the policies take and the league records
them. The training runs' folders are in training/paths.py.

Read these as module attributes (`paths.SERVER`), so a test can move them."""

from pathlib import Path

SERVER = Path(__file__).resolve().parents[1]  # the server/ folder
REPO = SERVER.parent


def checkpointPath(spec: str | Path) -> Path:
    """A checkpoint path as given, or relative to server/ or the repo root."""
    for path in (Path(spec), SERVER / spec, REPO / spec):
        if path.is_file():
            return path
    raise ValueError(f"no checkpoint at {spec}")


def portable(path: str | Path) -> str:
    """A path inside server/ relative to it (e.g. "training/checkpoints/<run>/best.pt"),
    so a registry copied to another machine still finds its checkpoints
    (`checkpointPath` resolves paths relative to server/). Others unchanged."""
    path = Path(path)
    try:
        return str(path.resolve().relative_to(SERVER))
    except ValueError:
        return str(path)
