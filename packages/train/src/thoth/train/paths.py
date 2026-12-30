"""The training runs' folders, all under training/ in the root (the working
directory, agents/paths.py), the league registry's file name, each
game's study settings (research/<game>/, from the root: its example run and
league configs, its benchmark, its study's constraints and jobs), and the
benchmarks' logs and the scores of the bots measured on them, and the oracles' measurements.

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
# a folder per game, research/<game>/: what is set for its study (its benchmark.toml among them)
STUDY_SETTINGS = agentPaths.ROOT / "research"
# a folder per game: its benchmark's store (benchmark.sqlite)
BENCHMARK_RECORDS = TRAINING / "benchmarks"
# a folder per game: an agent's measurements against its oracles (measurements.txt), the person's alone
ORACLE_RECORDS = TRAINING / "oracles"


def registryPath(leagueFolder: Path) -> Path:
    """The league's registry (an sqlite file) in its folder."""
    return leagueFolder / "league.sqlite"
