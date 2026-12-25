"""The training runs' folders, all under training/ in the root (the working
directory, agents/paths.py), the league registry's file name, and the
benchmarks: their files (packages/train/config/benchmarks/<game>/v<n>.toml,
from the root) and the scores of the bots measured on them.

Read these as module attributes (`paths.TB_LOGS`), so a test can move them."""

from pathlib import Path

from thoth.agents import paths as agentPaths

TRAINING = agentPaths.TRAINING
LOGS = TRAINING / "logs"  # console logs
TB_LOGS = LOGS / "tb"  # TensorBoard: one folder per training run, one per league
CHECKPOINTS = TRAINING / "checkpoints"  # one folder per training run by hand: best.pt, last.pt
# one folder per league, everything it uses and makes (LeagueConfig): its registry, its
# report, base/ (its base networks), imports/, runs/ (its training runs), deploy/ (its pick)
LEAGUES = TRAINING / "leagues"
# each game's benchmarks, a folder per game, a file per version
BENCHMARKS = agentPaths.ROOT / "packages" / "train" / "config" / "benchmarks"
# a bot's benchmark scores, a folder per game (a checkpoint's are beside it)
BOT_SCORES = TRAINING / "benchmarks"


def registryPath(leagueFolder: Path) -> Path:
    """The league's registry (an sqlite file) in its folder."""
    return leagueFolder / "league.sqlite"
