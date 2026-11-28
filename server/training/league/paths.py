"""Checkpoint paths the league records, portable between machines."""

from pathlib import Path

SERVER = Path(__file__).resolve().parents[2]  # the server/ folder


def portable(path) -> str:
    """A path inside server/ relative to it (e.g. "training/checkpoints/<run>/best.pt"),
    so a registry copied to another machine still finds its checkpoints
    (rl.policies.make resolves paths relative to server/). Others unchanged."""
    path = Path(path)
    try:
        return str(path.resolve().relative_to(SERVER))
    except ValueError:
        return str(path)
