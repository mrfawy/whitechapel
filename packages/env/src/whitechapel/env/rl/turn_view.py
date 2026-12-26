from whitechapel.env.commands.command import Command
from whitechapel.env.components.track.actor_type import ActorType
from whitechapel.env.engine import Engine
from whitechapel.env.rl.encoding import Encoding
from whitechapel.env.rl.game_facts import activeActor, currentState
from whitechapel.env.rl.side import Side
from whitechapel.env.rl.views.jack_view import JackView
from whitechapel.env.rl.views.police_view import PoliceView


class TurnView:
    """A game as its players read it, in the encoding's terms: whose turn it is,
    the legal commands and actions, and each side's view (core/viewed_game.py).
    The RL env (env/rl/env.py) reads its game through one, and so does a play
    session, so a policy plays and suggests exactly as in training
    (policies/game_view.py)."""

    def __init__(self, game: Engine, encoding: Encoding):
        self.game = game
        self.encoding = encoding

    def sideToMove(self) -> Side:
        return Side.jack if activeActor(self.game).actorType == ActorType.jack else Side.police

    def legalCommands(self) -> dict[int, Command]:
        """Action index -> command, for the side to move."""
        commands = currentState(self.game).getAvailableCommands(activeActor(self.game))
        return self.encoding.legalActions(self.sideToMove(), commands)

    def legalActions(self) -> list[int]:
        return sorted(self.legalCommands())

    def isToMove(self, side: Side) -> bool:
        return side == self.sideToMove()

    def sideView(self, side: Side) -> JackView | PoliceView:
        """What `side` may know of the game now (env/rl/views/)."""
        return JackView(self.game) if side == Side.jack else PoliceView(self.game)
