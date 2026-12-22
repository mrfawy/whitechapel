from enum import Enum


class TrainerState(str, Enum):
    """Where the trainer's unit is."""

    running = "running"
    done = "done"
    failed = "failed"
