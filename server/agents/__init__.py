"""The trained players: networks, their checkpoints, and a checkpoint as a policy
(doc/rl-review.md R6.2). This is the torch half of the learning code; the game's
environment and scripted policies (rl/) need none of it.

    agents/
      networks/          the actor and critic networks (NetworkSpec)
      checkpoint.py      a saved network and its meta: the only reader and writer of .pt files
      trained_policy.py  TrainedPolicy: a checkpoint as a Policy
      make_policy.py     makePolicy: a policy from a scripted name or a checkpoint path
      metric.py          the rate a run measures its learner by, as its checkpoints record it
      paths.py           where checkpoints are found
"""

from agents.make_policy import makePolicy

__all__ = ["makePolicy"]
