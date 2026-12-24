"""The training runs' folders, all under training/ in the root (the working
directory, agents/paths.py; doc/training-manual.md, section 1), and
the league registry's file name.

Read these as module attributes (`paths.TB_LOGS`), so a test can move them."""

from pathlib import Path

from whitechapel.agents.paths import ROOT

TRAINING = ROOT / "training"
LOGS = TRAINING / "logs"  # console logs
TB_LOGS = LOGS / "tb"  # TensorBoard: one folder per training run, one per league
CHECKPOINTS = TRAINING / "checkpoints"  # one folder per training run by hand: best.pt, last.pt
# one folder per league, everything it uses and makes (LeagueConfig): its registry, its
# report, base/ (its base networks), imports/, runs/ (its training runs), deploy/ (its pick)
LEAGUES = TRAINING / "leagues"
CURRICULA = TRAINING / "curricula"  # one folder per warm-up: each side's network and verdict
# one folder per network selection: warm-up/, rounds/, training/, its report
NETWORK_SELECTIONS = TRAINING / "network_selections"
# one folder per shaper selection: its candidates' runs/ and records (candidates/), its report and curves
SHAPER_SELECTIONS = TRAINING / "shaper_selections"
# one folder per showdown, named after its leagues: its runs/ (an evaluation each) and its report
SHOWDOWNS = TRAINING / "showdowns"


def registryPath(leagueFolder: Path) -> Path:
    """The league's registry (an sqlite file) in its folder."""
    return leagueFolder / "league.sqlite"
