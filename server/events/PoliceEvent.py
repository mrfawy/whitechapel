from commands.PoliceCommands import PoliceActor, PoliceLocation


class PolicePlaced:
    id = "police.placed"

    def __init__(self, actor: PoliceActor, at: PoliceLocation):
        super(PolicePlaced, self).__init__()
        self.actor = actor
        self.at = at
