from commands.command import Command


# the name the user chose (doc/refactor-plan.md), not ruff's ...Error
class IllegalCommand(Exception):  # noqa: N818
    """A command the rules don't allow now.

    legal: the commands they allow instead (empty when nobody can act: before a
    setup or after the game; an entered setup is checked against the rules
    instead, and `why` says what it breaks: Hell.setupErrors).
    """

    def __init__(self, cmd: Command, legal: list[Command], why: str = ""):
        self.cmd = cmd
        self.legal = legal
        self.why = why
        super().__init__(f"illegal command {cmd}" + (f": {why}" if why else "") + f"; legal now: {legal}")
