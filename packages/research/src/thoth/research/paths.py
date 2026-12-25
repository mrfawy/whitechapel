"""Where a study's files are: its harness, from the root (the working
directory, agents/paths.py), packages/train/config/research/<game>.toml,
and its outputs, training/research/<game>/: its queue and log
(queue.sqlite), its runs (runs/<label>/), its leagues (leagues/<label>/) and
the outer loop's latest proposal (proposal.txt).

Read these as module attributes (`paths.STUDIES`), so a test can move them."""

from thoth.agents import paths as agentPaths

HARNESSES = agentPaths.ROOT / "packages" / "train" / "config" / "research"  # a harness per game
STUDIES = agentPaths.TRAINING / "research"  # a folder per game's study
PUSHED_COMMIT = agentPaths.ROOT / ".pushed-commit"  # the commit `make remote-push` sent, where git is not
