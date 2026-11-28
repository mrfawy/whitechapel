from typing import Optional
from pydantic import BaseModel


class BoardLocation(BaseModel):
    id: str
    idx: int
    x: Optional[float]
    y: Optional[float]

    def __hash__(self):
        return hash(self.id)

    def __eq__(self, other):
        return self.id == other.id
