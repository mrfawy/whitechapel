from enum import Enum

from commands.JackCommands import JackLocation


class JackPlaced:
    id = "jack.placed"

    def __init__(self, at: JackLocation):
        super(JackPlaced, self).__init__()
        self.at = at
