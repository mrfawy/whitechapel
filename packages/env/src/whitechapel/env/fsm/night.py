from dataclasses import dataclass

from whitechapel.env.components.graph.jack_location import JackLocation
from whitechapel.env.components.graph.police_location import PoliceLocation
from whitechapel.env.components.track.move_track import TIME_OF_CRIME_WEIGHTS
from whitechapel.env.components.track.night_rules import NightRules
from whitechapel.env.fsm.game_options import GameOptions


@dataclass(frozen=True)
class Night:
    """One night as its phases play it (NightPhase): which night it is, its rules
    (nights.py), where it starts from (none of it on night 1) and how the game is
    driven."""

    number: int  # 0 to 3: the first night is FIRST_NIGHT
    rules: NightRules
    priorPolice: tuple[PoliceLocation, ...] = ()  # where the officers ended last night
    priorMurders: tuple[JackLocation, ...] = ()  # every murder before tonight's
    options: GameOptions = GameOptions()  # an entered setup, a reported Jack
    timeOfCrimeWeights: tuple[float, ...] = TIME_OF_CRIME_WEIGHTS  # the Time of the Crime's draw, I to V (G5)
