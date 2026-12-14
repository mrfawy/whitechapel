from enum import Enum


class GameEnd(Enum):
    """How the game ended (rulebook pp. 15, 17, 18). The one record of it: the
    game answers it (Game.end), and the RL outcome (rl/outcome.py) and the
    clients read it."""

    jackEscaped = "jackEscaped"  # reached his hideout at the end of the last night
    jackArrested = "jackArrested"
    jackStuck = "jackStuck"  # no legal move, or out of moves without reaching his hideout

    @property
    def jackWon(self) -> bool:
        return self is GameEnd.jackEscaped
