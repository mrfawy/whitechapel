from pydantic import BaseModel

import game_config
from components.graph.jack_location import JackLocation
from components.graph.police_location import PoliceLocation


class LevelConfig(BaseModel):
    priorPoliceLocations: list[PoliceLocation] | None = None
    priorKillLocations: list[JackLocation] | None = None
    availableCoachMoves: int
    availableAlleyMoves: int
    # weights for the Time of the Crime at I, II, III, IV, V (G5)
    timeOfCrimeWeights: list[float] = game_config.TIME_OF_CRIME_WEIGHTS
    # night 3: two murders, police act first (rulebook p. 21, G4)
    doubleEvent: bool = False
    # how the game is driven (GameOptions): wait for an entered setup; Jack reported, position unknown
    setupEntered: bool = False
    jackReported: bool = False
