from dataclasses import dataclass


@dataclass(frozen=True)
class Question:
    """A question for the human, and what happens if it gets no answer."""

    text: str
    default: str
