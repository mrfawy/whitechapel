"""How far the warm-ups on this machine have come (doc/rl-review.md R6.6): what
`make league-status` shows while a league waits for its warm-up."""

from pathlib import Path

from whitechapel.core.side import Side
from whitechapel.train import paths


def warmupProgress(sides: tuple[Side, Side], root: Path | None = None) -> list[str]:
    """Per warm-up (curriculum folder), per side of `sides`: done (with its
    verdict, when there is one) or not yet. The first side's network is made
    first, then the second's."""
    root = paths.CURRICULA if root is None else Path(root)
    lines = []
    for folder in sorted(p for p in root.glob("*") if p.is_dir()) if root.exists() else []:
        lines.append(f"warm-up {folder.name}:")
        for side in sides:
            network, verdict = folder / f"{side.value}.pt", folder / f"{side.value}.txt"
            lines.append(f"  {side.value}: " + ("done" if network.exists() else "not yet"))
            if verdict.exists():
                lines.append(f"    {verdict.read_text().strip()}")
    return lines
