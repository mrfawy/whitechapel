from collections.abc import Sequence
from dataclasses import dataclass

from whitechapel.play import Suggestion
from whitechapel.play.event_log import EventLog
from whitechapel.ui.client.button import Button
from whitechapel.ui.client.panel_line import PanelLine


@dataclass(frozen=True)
class PanelContent:
    """What the panel shows, top to bottom: the header, what to tell the police
    at the board, the prompt and its hint, the policy's suggestions, the
    buttons (the moves, then the tools), the messages, and the running log."""

    header: Sequence[PanelLine]
    tell: str | None
    prompt: str
    hint: str | None
    suggestions: list[Suggestion]
    actions: list[Button]
    tools: list[Button]
    messages: Sequence[PanelLine]
    log: EventLog
