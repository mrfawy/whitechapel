from dataclasses import dataclass

from whitechapel.env.components.track.actor_type import ActorType


@dataclass(frozen=True)
class LogLine:
    """A line of a game's running log (`EventLog`): its text, and whose it is
    (Jack, an officer, or nobody: a night's header), which a client may show
    in that side's colour."""

    text: str
    actor: ActorType | None = None
