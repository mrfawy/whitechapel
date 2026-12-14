from dataclasses import dataclass

from whitechapel.env.commands.command import Command


@dataclass(frozen=True)
class Suggestion:
    """A move a policy suggests: the command, the policy's probability for it
    (None for a scripted bot, which just picks one), and a label for people."""

    command: Command
    probability: float | None
    label: str
