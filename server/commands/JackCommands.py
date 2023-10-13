from typing import List, Optional
from pydantic import BaseModel

from commands.Command import Command
from components.graph.JackGraph import JackLocation


class PlaceJack(Command):
    def __init__(self, loc: JackLocation):
        super(Command, self).__init__()
        self.at = loc


class MoveJackMask:
    def __init__(self, to: List[JackLocation]):
        super(MoveJackMask, self).__init__()
        self.to = to


class MoveJackNormal(Command):
    def __init__(self, to: JackLocation):
        super(Command, self).__init__()
        self.to = to


class JackNoop(Command):
    def __init__(self):
        super(JackNoop, self).__init__()
