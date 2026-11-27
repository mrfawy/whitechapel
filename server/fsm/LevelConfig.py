from typing import List, Optional
from pydantic import BaseModel

import GameConfig as cfg
from components.graph.JackGraph import JackLocation

from components.graph.PoliceGraph import PoliceLocation


class LevelConfig(BaseModel):
    priorPoliceLocations: Optional[List[PoliceLocation]] = None
    priorKillLocations: Optional[List[JackLocation]] = None
    availableCoachMoves: int
    availableAlleyMoves: int
    # weights for the Time of the Crime at I, II, III, IV, V (G5)
    timeOfCrimeWeights: List[float] = cfg.TIME_OF_CRIME_WEIGHTS
    # night 3: two murders, police act first (rulebook p. 21, G4)
    doubleEvent: bool = False
