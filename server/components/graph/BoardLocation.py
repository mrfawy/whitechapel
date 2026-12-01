from pydantic import BaseModel


class BoardLocation(BaseModel):
    id: str
    idx: int
    x: float | None
    y: float | None

    def __hash__(self):
        return hash(self.id)

    def __eq__(self, other):
        return isinstance(other, BoardLocation) and self.id == other.id
