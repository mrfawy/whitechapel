from pydantic import BaseModel

from commands.Command import Command


class JackLocation(BaseModel):
    id: int


class PlaceJack(Command):
    def __init__(self, loc: JackLocation):
        super(Command, self).__init__()
        self.loc = loc
