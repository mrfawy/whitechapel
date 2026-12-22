from typing import Protocol


class Consultant(Protocol):
    """Answers questions about the leagues, so nothing else reads their storage."""

    def ask(self, question: str) -> str: ...
