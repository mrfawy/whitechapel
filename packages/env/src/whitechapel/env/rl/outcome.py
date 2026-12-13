from enum import IntEnum

from whitechapel.env.fsm.game_end import GameEnd


class Outcome(IntEnum):
    """How an episode ended: the game's end, or a single night Jack got home from.
    Ints, because training libraries stack infos as numbers; the names and
    values are saved (infos, the golden games), so they never change."""

    JACK_ESCAPED = 1  # declared his escape on the last night
    JACK_ARRESTED = 2
    JACK_OUT_OF_MOVES = 3  # or no legal move left
    JACK_ESCAPED_NIGHT = 4  # single-night mode: got home tonight

    @classmethod
    def of(cls, end: GameEnd | None) -> "Outcome":
        """The outcome of an episode over with the game's `end`; None: a single
        night is over, the game going on, so Jack got home."""
        return ENDS[end]

    @property
    def jackWon(self) -> bool:
        return self in (Outcome.JACK_ESCAPED, Outcome.JACK_ESCAPED_NIGHT)


ENDS = {
    GameEnd.jackEscaped: Outcome.JACK_ESCAPED,
    GameEnd.jackArrested: Outcome.JACK_ARRESTED,
    GameEnd.jackStuck: Outcome.JACK_OUT_OF_MOVES,
    None: Outcome.JACK_ESCAPED_NIGHT,
}
