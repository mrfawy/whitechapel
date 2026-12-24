"""Where things are on disk, for the game's learning code: the root that run
outputs and checkpoint specs are relative to, the folder everything training
and play produce goes to (training/), and checkpoint paths as the policies
take them and the league records them. The training runs' folders are in
train/paths.py.

The root is the working directory. The commands run from the repository's root
(make, the Docker images), so the run outputs land in <repo>/training/ and a
league's registry records checkpoints as "training/leagues/<name>/runs/.../last.pt":
a registry copied to another machine finds its checkpoints there as long as the
commands run from that machine's root.

Read these as module attributes (`paths.ROOT`), so a test can move them."""

from pathlib import Path

ROOT = Path.cwd()
TRAINING = ROOT / "training"  # what training and play produce (doc/training-manual.md, section 1)
PLAY_TRACES = TRAINING / "play" / "traces"  # the games played or watched on the board (doc/telemetry.md)


def checkpointPath(spec: str | Path) -> Path:
    """A checkpoint path as given, or relative to the root."""
    for path in (Path(spec), ROOT / spec):
        if path.is_file():
            return path
    raise ValueError(f"no checkpoint at {spec}")


def portable(path: str | Path) -> str:
    """A path inside the root relative to it (e.g. "training/checkpoints/<run>/best.pt"),
    so a registry copied to another machine still finds its checkpoints
    (`checkpointPath` resolves paths relative to the root). Others unchanged."""
    path = Path(path)
    try:
        return str(path.resolve().relative_to(ROOT.resolve()))
    except ValueError:
        return str(path)
