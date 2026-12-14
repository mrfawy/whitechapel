"""How a config or a flag names a player: a checkpoint by its path (a `.pt`
file), anything else by the name a game registers a scripted policy under."""

CHECKPOINT_SUFFIX = ".pt"


def isCheckpoint(spec: str) -> bool:
    """Whether the spec names a checkpoint (its path) rather than a scripted policy."""
    return spec.endswith(CHECKPOINT_SUFFIX)
