from dataclasses import dataclass


@dataclass(frozen=True)
class ImitationResult:
    """What an imitation's rounds produced (imitate.learn): how often the
    network's likeliest move is the teacher's on decisions it didn't train on,
    and why its rounds ended."""

    agreement: float
    stopped: str
