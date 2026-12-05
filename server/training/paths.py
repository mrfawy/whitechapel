"""The training runs' folders, all under server/training/ (doc/training-manual.md,
section 1), and the league registry's file name. The game-side paths
(server/, the repo, checkpoint specs) are in agents/paths.py.

Read these as module attributes (`paths.TB_LOGS`), so a test can move them."""

from pathlib import Path

from agents.paths import SERVER

TRAINING = SERVER / "training"
LOGS = TRAINING / "logs"  # console logs, showdown tables
TB_LOGS = LOGS / "tb"  # TensorBoard: one folder per training run, one per league
CHECKPOINTS = TRAINING / "checkpoints"  # one folder per training run by hand: best.pt, last.pt
# one folder per league, everything it uses and makes (LeagueConfig): its registry, its
# report, base/ (its base networks), imports/, runs/ (its training runs), deploy/ (its pick)
LEAGUES = TRAINING / "leagues"
CURRICULA = TRAINING / "curricula"  # one folder per warm-up: each side's network and verdict
# one folder per network selection: warm-up/, rounds/, training/, its report (apart from its
# code, training/network_select/, which a push must not leave out with the results)
NETWORK_SELECTIONS = TRAINING / "network_selections"


def registryPath(leagueFolder: Path) -> Path:
    """The league's registry (an sqlite file) in its folder."""
    return leagueFolder / "league.sqlite"
