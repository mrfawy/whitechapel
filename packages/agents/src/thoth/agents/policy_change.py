"""How a network's policy differs from another's at one position: what the
`moved` probe (probes/moved.py, which a league's run diagnostics run)
measures between a run's network and its start."""

from typing import Any

import numpy as np

from thoth.agents.trained_policy import TrainedPolicy

TINY = 1e-12  # a probability floor, so a move one network never plays doesn't make the divergence infinite


def policyChange(end: TrainedPolicy, start: TrainedPolicy, env: Any) -> tuple[float, float, float]:
    """At one position, a decision of both networks' side: whether the likeliest
    legal move changed (1 or 0), the KL of the end network's legal-move
    probabilities from the start's (in nats), and their entropy. The moves are
    the game's, so two networks of different representations compare too."""
    endProbabilities, startProbabilities = end.probabilities(env), start.probabilities(env)
    legal = sorted(endProbabilities)
    p = np.maximum([endProbabilities[action] for action in legal], TINY)
    q = np.maximum([startProbabilities.get(action, 0.0) for action in legal], TINY)
    p, q = p / p.sum(), q / q.sum()
    changed = float(np.argmax(p) != np.argmax(q))
    return changed, float(np.sum(p * np.log(p / q))), float(-np.sum(p * np.log(p)))
