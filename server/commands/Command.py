from typing import Dict, Optional


class CommandMask:
    def __init__(self):
        super(CommandMask, self).__init__()


class Command:
    def __init__(self):
        super(Command, self).__init__()

    def getMask(self) -> Optional[Dict[str, CommandMask]]:
        pass


class Noop(Command):
    def __init__(self):
        super(Noop, self).__init__()
