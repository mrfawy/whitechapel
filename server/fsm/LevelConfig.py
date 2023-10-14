from typing import List, Optional
from pydantic import BaseModel
from components.graph.JackGraph import JackLocation

from components.graph.PoliceGraph import PoliceLocation


class LevelConfig(BaseModel):
    priorPoliceLocations: Optional[List[PoliceLocation]] = None
    priorKillLocations: Optional[List[JackLocation]] = None
    availableCoachMoves: int
    availableAlleyMoves: int
