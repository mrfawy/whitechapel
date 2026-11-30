from typing import List, Optional
from pydantic import BaseModel

import GameConfig as cfg
from components.graph.JackLocation import JackLocation

from components.graph.PoliceLocation import PoliceLocation


class LevelConfig(BaseModel):
    priorPoliceLocations: Optional[List[PoliceLocation]] = None
    priorKillLocations: Optional[List[JackLocation]] = None
    availableCoachMoves: int
    availableAlleyMoves: int
    # weights for the Time of the Crime at I, II, III, IV, V (G5)
    timeOfCrimeWeights: List[float] = cfg.TIME_OF_CRIME_WEIGHTS
    # night 3: two murders, police act first (rulebook p. 21, G4)
    doubleEvent: bool = False
    # how the game is driven (GameOptions): wait for an entered setup; Jack reported, position unknown
    setupEntered: bool = False
    jackReported: bool = False
