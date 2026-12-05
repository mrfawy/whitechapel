"""The registry spec (a bot name or a checkpoint path) a policy was made from."""


def specOf(policy) -> str:
    """A network's checkpoint path, or a bot's name (the toy bots' names are their specs)."""
    if hasattr(policy, "path"):
        return str(policy.path)
    return policy.name
