from typing import Optional
from pydantic import BaseModel

from commands.Command import Command
from components.JackGraph import JackLocation


class PlaceJack(Command):
    def __init__(self, loc: JackLocation):
        super(Command, self).__init__()
        self.at = loc


class JackMoved(Command):
    def __init__(self, to: JackLocation):
        super(Command, self).__init__()
        self.to = to
