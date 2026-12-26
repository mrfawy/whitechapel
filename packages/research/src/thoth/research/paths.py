"""Where a study's files are: its constraints, in the game's study settings
(research/<game>/, train/paths.py: one file per kind of job,
train_constraints.toml and league_constraints.toml), and its outputs, training/research/<game>/: its queue and log
(queue.sqlite), its runs (runs/<label>/), its leagues (leagues/<label>/) and
its runners' log (runner.log).

Read these as module attributes (`paths.STUDIES`), so a test can move them."""

from thoth.agents import paths as agentPaths

STUDIES = agentPaths.TRAINING / "research"  # a folder per game's study
PUSHED_COMMIT = agentPaths.ROOT / ".pushed-commit"  # the commit `make remote-push` sent, where git is not
