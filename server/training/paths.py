"""The training runs' folders, all under server/training/ (doc/rl-review.md
Appendix D), and the league registry's file name. The game-side paths
(server/, the repo, checkpoint specs) are in rl/paths.py.

Read these as module attributes (`paths.TB_LOGS`), so a test can move them."""

from pathlib import Path

from rl.paths import SERVER

TRAINING = SERVER / "training"
LOGS = TRAINING / "logs"  # console logs, showdown tables
TB_LOGS = LOGS / "tb"  # TensorBoard: one folder per training run, one per league
CHECKPOINTS = TRAINING / "checkpoints"  # one folder per training run: best.pt, last.pt
LEAGUES = TRAINING / "leagues"  # one folder per league: its registry and plain networks
CURRICULA = TRAINING / "curricula"  # one folder per curriculum: each stage's network, the result
DEPLOY = TRAINING / "deploy"  # one folder per league: its deployment pick (jack.pt, police.pt)


def registryPath(leagueFolder: Path) -> Path:
    """The league's registry (an sqlite file) in its folder."""
    return leagueFolder / "league.sqlite"
