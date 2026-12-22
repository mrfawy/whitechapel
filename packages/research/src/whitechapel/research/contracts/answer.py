from dataclasses import dataclass


@dataclass(frozen=True)
class Answer:
    """The human's answer to a question, by the question's id."""

    question: int
    text: str
