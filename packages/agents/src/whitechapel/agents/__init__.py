"""The trained players: networks, their checkpoints, and a checkpoint as a policy
(doc/rl-review.md R6.2). This is the torch half of the learning code; the game's
environment and scripted policies (env/rl/) need none of it.

    agents/
      networks/          the actor and critic networks (NetworkSpec)
      checkpoint.py      a saved network and its meta: the only reader and writer of .pt files
      trained_policy.py  TrainedPolicy: a checkpoint as a Policy
      make_policy.py     makePolicy: a policy from a scripted name or a checkpoint path
      spec.py            isCheckpoint: whether a spec names a checkpoint
      paths.py           where checkpoints are found
"""

from whitechapel.agents.make_policy import makePolicy
from whitechapel.agents.spec import isCheckpoint

__all__ = ["isCheckpoint", "makePolicy"]
