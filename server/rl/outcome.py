from enum import IntEnum


class Outcome(IntEnum):
    """How an episode ended. Ints, because training libraries stack infos as numbers."""

    JACK_ESCAPED = 1  # declared his escape on the last night
    JACK_ARRESTED = 2
    JACK_OUT_OF_MOVES = 3  # or no legal move left
    JACK_ESCAPED_NIGHT = 4  # single-night mode: got home tonight

    @property
    def jackWon(self) -> bool:
        return self in (Outcome.JACK_ESCAPED, Outcome.JACK_ESCAPED_NIGHT)
