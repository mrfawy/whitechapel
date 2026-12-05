"""The registry spec (a bot name or a checkpoint path) a policy was made from."""

from rl.policies import make, names
from rl.side import Side

BOT_SPECS = {(side, make(side, name).name): name for side in Side for name in names(side)}


def specOf(policy) -> str:
    """A network's checkpoint path, or a bot's name as rl.policies.make takes it."""
    if hasattr(policy, "path"):
        return str(policy.path)
    return BOT_SPECS[(Side(policy.side.value), policy.name)]
