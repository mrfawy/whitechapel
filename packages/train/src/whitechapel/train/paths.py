"""The training runs' folders, all under training/ in the root (the working
directory, agents/paths.py; doc/training-manual.md, section 1), and
the league registry's file name.

Read these as module attributes (`paths.TB_LOGS`), so a test can move them."""

from pathlib import Path

from whitechapel.agents import paths as agentPaths

TRAINING = agentPaths.TRAINING
LOGS = TRAINING / "logs"  # console logs
TB_LOGS = LOGS / "tb"  # TensorBoard: one folder per training run, one per league
CHECKPOINTS = TRAINING / "checkpoints"  # one folder per training run by hand: best.pt, last.pt
# one folder per league, everything it uses and makes (LeagueConfig): its registry, its
# report, base/ (its base networks), imports/, runs/ (its training runs), deploy/ (its pick)
LEAGUES = TRAINING / "leagues"
CURRICULA = TRAINING / "curricula"  # one folder per warm-up: each side's network and verdict
# one folder per selection, whatever its kind: its candidates' runs/ and records (candidates/,
# preparations/), its seed and values (selection.json), its report and curves
SELECTIONS = TRAINING / "selections"


def registryPath(leagueFolder: Path) -> Path:
    """The league's registry (an sqlite file) in its folder."""
    return leagueFolder / "league.sqlite"
