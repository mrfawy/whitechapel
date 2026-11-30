from dataclasses import dataclass
from typing import Optional

from commands.Command import Command


@dataclass
class Suggestion:
    """A move a policy suggests: the command, the policy's probability for it
    (None for a scripted bot, which just picks one), and a label for people."""

    command: Command
    probability: Optional[float]
    label: str
