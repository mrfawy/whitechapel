from enum import Enum

from whitechapel.ui import palette


class ButtonTone(str, Enum):
    """How a button looks: an ordinary one, a main action (laid out full width),
    a picked option, or a warning."""

    normal = "normal"
    primary = "primary"
    chosen = "chosen"
    warn = "warn"

    @property
    def fill(self) -> tuple[int, int, int]:
        if self in (ButtonTone.primary, ButtonTone.chosen):
            return palette.BUTTON_PRIMARY
        if self == ButtonTone.warn:
            return palette.BUTTON_WARN
        return palette.BUTTON_NORMAL
