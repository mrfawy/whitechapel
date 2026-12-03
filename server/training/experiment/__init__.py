"""An experiment (doc/rl-review.md, "Where we are"): which network shape learns,
compared on one fixed protocol. For each network in the list, a warm-up copy of
the side's import (an earlier league's pick); then, for each seed, a training
run from that copy against one fixed opponent, and the last checkpoint measured
against fixed yardsticks on fixed games. A network whose copy fails the warm-up's
pass check gets no runs: it can't hold what we already have.

Everything goes to training/experiments/<name>/: copies/ (each network's copy
and its record), runs/ (the runs' checkpoints), records/ (one per run), and
report.txt, the table that compares the networks. It resumes where it stopped:
a copy or a run with its record is done."""
