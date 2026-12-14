from whitechapel.env.commands.command import Command
from whitechapel.env.commands.police_commands import MovePolice, PoliceArrest, PoliceSearch
from whitechapel.env.rl.police_action_kind import PoliceActionKind

POLICE_SPOT_ACTIONS = (PoliceActionKind.search, PoliceActionKind.arrest)  # a block per kind, after the moves


class PoliceActions:
    """The police's actions (a SideActions): moving the active officer to each
    crossing, then a block of each spot per POLICE_SPOT_ACTIONS kind. Read and
    make indices with these methods, never by index arithmetic."""

    def __init__(self, spots: int, crossings: int):
        self.spots = spots
        self.crossings = crossings
        self.size = crossings + len(POLICE_SPOT_ACTIONS) * spots

    def encode(self, command: Command) -> int:
        if isinstance(command, MovePolice):
            return self.move(command.to.idx)
        if isinstance(command, PoliceSearch):
            return self.search(command.at.idx)
        if isinstance(command, PoliceArrest):
            return self.arrest(command.at.idx)
        raise ValueError(f"{command} is not one of the police's commands")

    def move(self, crossing: int) -> int:
        return crossing

    def search(self, spot: int) -> int:
        return self._spotAction(PoliceActionKind.search, spot)

    def arrest(self, spot: int) -> int:
        return self._spotAction(PoliceActionKind.arrest, spot)

    def kind(self, action: int) -> PoliceActionKind:
        if action < self.crossings:
            return PoliceActionKind.move
        return POLICE_SPOT_ACTIONS[(action - self.crossings) // self.spots]

    def target(self, action: int) -> int:
        """The crossing idx a move goes to, or the spot idx searched or arrested at."""
        if action < self.crossings:
            return action
        return (action - self.crossings) % self.spots

    def _spotAction(self, kind: PoliceActionKind, spot: int) -> int:
        return self.crossings + POLICE_SPOT_ACTIONS.index(kind) * self.spots + spot
