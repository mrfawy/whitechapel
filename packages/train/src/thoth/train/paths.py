"""The training runs' folders, all under training/ in the root (the working
directory, agents/paths.py), the league registry's file name, and the
benchmarks: their configs (packages/train/config/benchmarks/<game>.toml,
from the root), their logs and the scores of the bots measured on them.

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
# each game's benchmark config, a file per game
BENCHMARKS = agentPaths.ROOT / "packages" / "train" / "config" / "benchmarks"
# a folder per game: its benchmark's log, and the bots' scores (a checkpoint's are beside it)
BENCHMARK_RECORDS = TRAINING / "benchmarks"


def registryPath(leagueFolder: Path) -> Path:
    """The league's registry (an sqlite file) in its folder."""
    return leagueFolder / "league.sqlite"
