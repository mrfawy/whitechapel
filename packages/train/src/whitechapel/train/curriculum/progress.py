"""How far the warm-ups on this machine have come (doc/rl-review.md R6.6): what
`make league-status` shows while a league waits for its warm-up."""

from pathlib import Path

from whitechapel.core.population import Population
from whitechapel.train import paths


def warmupProgress(populations: tuple[Population, ...], root: Path | None = None) -> list[str]:
    """Per warm-up (curriculum folder), per population: done (with its verdict,
    when there is one) or not yet. The populations' networks are made in order."""
    root = paths.CURRICULA if root is None else Path(root)
    lines = []
    for folder in sorted(p for p in root.glob("*") if p.is_dir()) if root.exists() else []:
        lines.append(f"warm-up {folder.name}:")
        for players in populations:
            network, verdict = folder / f"{players.name}.pt", folder / f"{players.name}.txt"
            lines.append(f"  {players.name}: " + ("done" if network.exists() else "not yet"))
            if verdict.exists():
                lines.append(f"    {verdict.read_text().strip()}")
    return lines
