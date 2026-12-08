from dataclasses import dataclass

from whitechapel.env import game_config
from whitechapel.env.components.graph.jack_location import JackLocation
from whitechapel.env.components.graph.police_location import PoliceLocation
from whitechapel.env.fsm.game_options import GameOptions


@dataclass(frozen=True)
class LevelConfig:
    availableCoachMoves: int
    availableAlleyMoves: int
    # where the officers ended last night, and every murder so far; none on night 1
    priorPoliceLocations: tuple[PoliceLocation, ...] = ()
    priorKillLocations: tuple[JackLocation, ...] = ()
    # weights for the Time of the Crime at I, II, III, IV, V (G5)
    timeOfCrimeWeights: tuple[float, ...] = game_config.TIME_OF_CRIME_WEIGHTS
    # night 3: two murders, police act first (rulebook p. 21, G4)
    doubleEvent: bool = False
    # how the game is driven: an entered setup, a reported Jack
    options: GameOptions = GameOptions()
