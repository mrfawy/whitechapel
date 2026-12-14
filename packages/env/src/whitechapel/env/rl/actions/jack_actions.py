from whitechapel.env.commands.command import Command
from whitechapel.env.commands.jack_commands import DeclareEscape, JackMove, SkipDeclare
from whitechapel.env.components.track.move_kind import MoveKind

JACK_MOVE_KINDS = (MoveKind.normal, MoveKind.alley, MoveKind.coach)  # a block of moves per kind, in this order
JACK_DECISIONS = (DeclareEscape, SkipDeclare)  # after the moves: on his hideout, declare or stay silent


class JackActions:
    """Jack's actions (a SideActions): a block of a move to each spot per kind
    (JACK_MOVE_KINDS, kind-major), then his decisions (JACK_DECISIONS). Read and
    make indices with these methods, never by index arithmetic."""

    def __init__(self, spots: int):
        self.spots = spots
        self.declare = len(JACK_MOVE_KINDS) * spots
        self.skip = self.declare + 1
        self.size = self.declare + len(JACK_DECISIONS)

    def encode(self, command: Command) -> int:
        if isinstance(command, DeclareEscape):
            return self.declare
        if isinstance(command, SkipDeclare):
            return self.skip
        if isinstance(command, JackMove):
            return self.move(command.kind, command.to.idx)
        raise ValueError(f"{command} is not one of Jack's commands")

    def move(self, kind: MoveKind, spot: int) -> int:
        """The action moving Jack to `spot` (an idx) by `kind`."""
        return JACK_MOVE_KINDS.index(kind) * self.spots + spot

    def isMove(self, action: int) -> bool:
        """A move (not declaring or staying silent)."""
        return action < self.declare

    def moveKind(self, action: int) -> MoveKind:
        """How a move action moves Jack."""
        return JACK_MOVE_KINDS[action // self.spots]

    def moveSpot(self, action: int) -> int:
        """Where a move action takes Jack (a spot idx)."""
        return action % self.spots
