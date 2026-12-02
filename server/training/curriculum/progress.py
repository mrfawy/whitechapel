"""How far the warm-ups on this machine have come (doc/rl-review.md R6.6): what
`make league-status` shows while a league waits for its warm-up."""

from pathlib import Path

from rl.side import Side
from training import paths
from training.curriculum.curriculum import Curriculum
from training.curriculum.stages import PLANS


def warmupProgress(root: Path | None = None) -> list[str]:
    """Per warm-up (curriculum folder), per side, the stages done with their
    verdicts, and the next stage; sides run Jack first, then the police."""
    root = paths.CURRICULA if root is None else Path(root)
    lines = []
    for folder in sorted(p for p in root.glob("*") if p.is_dir()) if root.exists() else []:
        plan = Curriculum.planOf(folder)
        lines.append(f"warm-up {folder.name} ({plan}):")
        for side in Side:
            stages = PLANS[plan][side]
            verdicts = [folder / side.value / f"{s.name}.txt" for s in stages]
            done = [v.read_text().strip() for v in verdicts if v.exists()]
            following = f", next: {stages[len(done)].name}" if len(done) < len(stages) else ""
            lines.append(f"  {side.value}: {len(done)} of {len(stages)} stages done{following}")
            lines += [f"    {line}" for line in done]
    return lines
