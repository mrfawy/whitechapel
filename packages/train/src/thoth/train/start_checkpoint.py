from thoth.agents.checkpoint import Checkpoint
from thoth.agents.paths import checkpointPath
from thoth.train.train_config import TrainConfig


def startCheckpoint(config: TrainConfig) -> Checkpoint | None:
    """The checkpoint the run starts from (its side's `start`), checked to be the
    learner's side; None for a run that starts from a new network."""
    if not config.start:
        return None
    checkpoint = Checkpoint.load(checkpointPath(config.start))
    if checkpoint.side != config.side.value:
        raise ValueError(f"{config.start} is a {checkpoint.side} checkpoint; this run trains {config.side.value}")
    return checkpoint
