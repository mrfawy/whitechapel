from typing import List, Optional
from pydantic import BaseModel


class LevelConfig(BaseModel):
    id: int  # 4 levels total
    priorPoliceLocations: Optional[List] = None
    priorKillLocations: Optional[List] = None
    availableCoachMoves: int
    availableAlleyMoves: int
