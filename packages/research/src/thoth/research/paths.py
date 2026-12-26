"""Where a study's files are: its constraints, from the root (the working
directory, agents/paths.py), packages/research/config/<game>/ (one file per
kind of job: train_constraints.toml, league_constraints.toml), and its
outputs, training/research/<game>/: its queue and log
(queue.sqlite), its runs (runs/<label>/), its leagues (leagues/<label>/) and
its runners' log (runner.log).

Read these as module attributes (`paths.STUDIES`), so a test can move them."""

from thoth.agents import paths as agentPaths

CONSTRAINTS = agentPaths.ROOT / "packages" / "research" / "config"  # a folder of constraints per game
STUDIES = agentPaths.TRAINING / "research"  # a folder per game's study
PUSHED_COMMIT = agentPaths.ROOT / ".pushed-commit"  # the commit `make remote-push` sent, where git is not
