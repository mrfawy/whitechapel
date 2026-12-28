from dataclasses import dataclass


@dataclass(frozen=True)
class JobRecipe:
    """What a job does, read from its config, whatever it is named: its method
    (a league, or a run's objective: ppo, imitate) and the checkpoints its
    networks start from."""

    method: str
    starts: tuple[str, ...]
