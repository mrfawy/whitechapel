from dataclasses import dataclass

from whitechapel.research.contracts.trainer_state import TrainerState


@dataclass(frozen=True)
class TrainerStatus:
    """The trainer's unit: running, done or failed (with the reason)."""

    state: TrainerState
    reason: str = ""
