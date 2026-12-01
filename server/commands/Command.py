class CommandMask:
    def __init__(self):
        super().__init__()


class Command:
    def __init__(self):
        super().__init__()

    def getMask(self) -> dict[str, CommandMask] | None:
        pass


class Noop(Command):
    def __init__(self):
        super().__init__()
