from whitechapel.env.commands.command import Command


class IllegalCommandError(Exception):
    """A command the rules don't allow now.

    legal: the commands they allow instead (empty when nobody can act: before a
    setup or after the game; an entered setup is checked against the rules
    instead, and `why` says what it breaks: Hell.setupErrors).
    """

    def __init__(self, command: Command, legal: list[Command], why: str = ""):
        self.command = command
        self.legal = legal
        self.why = why
        super().__init__(f"illegal command {command}" + (f": {why}" if why else "") + f"; legal now: {legal}")
