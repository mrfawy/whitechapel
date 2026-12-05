from agents.paths import checkpointPath
from rl.policies import Policy, make
from rl.side import Side


def makePolicy(side: Side, spec: str, greedy: bool = False) -> Policy:
    """A policy for `side`: a checkpoint (.pt), or a scripted policy by name.

    greedy: a trained policy takes its most likely action (it samples otherwise,
    as in training); scripted policies ignore it."""
    side = Side(side)
    if not spec.endswith(".pt"):
        return make(side, spec)
    from agents.trained_policy import TrainedPolicy  # torch only for a checkpoint: a game of bots runs without it

    policy = TrainedPolicy(checkpointPath(spec), greedy=greedy)
    if policy.side != side:
        raise ValueError(f"{spec} plays {policy.side.value}, not {side.value}")
    return policy
