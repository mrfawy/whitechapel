"""Stands in for the league's command in the trainer's tests: records its
arguments in league-calls.txt (in its working directory) and fails when one
of them is --fail."""

import sys
from pathlib import Path

with Path("league-calls.txt").open("a") as calls:
    calls.write(" ".join(sys.argv[1:]) + "\n")
sys.exit(1 if "--fail" in sys.argv else 0)
