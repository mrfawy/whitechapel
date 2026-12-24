"""How a network's policy differs from another's at one position: what a run's
diagnostics (train/diagnostics/run_probe.py) and the `moved` probe
(probes/moved.py) measure between a run's network and its start, the same way."""

from typing import Any

import numpy as np

from whitechapel.agents.trained_policy import TrainedPolicy

TINY = 1e-12  # a probability floor, so a move one network never plays doesn't make the divergence infinite


def policyChange(end: TrainedPolicy, start: TrainedPolicy, env: Any, mask: np.ndarray) -> tuple[float, float, float]:
    """At one position (`mask`: its legal moves): whether the likeliest legal
    move changed (1 or 0), the KL of the end network's legal-move probabilities
    from the start's (in nats), and their entropy."""
    legal = np.flatnonzero(mask)
    p = np.maximum(end.probabilities(env)[legal], TINY)
    q = np.maximum(start.probabilities(env)[legal], TINY)
    p, q = p / p.sum(), q / q.sum()
    changed = float(np.argmax(p) != np.argmax(q))
    return changed, float(np.sum(p * np.log(p / q))), float(-np.sum(p * np.log(p)))
