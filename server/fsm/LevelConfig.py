from typing import List, Optional
from pydantic import BaseModel


class LevelConfig(BaseModel):
    priorPoliceLocations: Optional[List] = None
    priorKillLocations: Optional[List] = None
    availableCoachMoves: int
    availableAlleyMoves: int
