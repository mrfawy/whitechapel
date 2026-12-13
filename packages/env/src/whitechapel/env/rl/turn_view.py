from whitechapel.core.observation_keys import ACTION_MASK, OBSERVATION
from whitechapel.env.commands.command import Command
from whitechapel.env.components.track.actor_type import ActorType
from whitechapel.env.game import Game
from whitechapel.env.rl.encoding import Encoding
from whitechapel.env.rl.game_facts import activeActor, currentState
from whitechapel.env.rl.side import Side


class TurnView:
    """A game as its players read it, in the encoding's terms: whose turn it is,
    the legal commands and actions, and each side's observation. The RL env
    (env/rl/env.py) reads its game through one, and so does a play session, so
    a policy plays and suggests exactly as in training (policies/game_view.py)."""

    def __init__(self, game: Game, encoding: Encoding):
        self.game = game
        self.encoding = encoding

    def sideToMove(self) -> Side:
        return Side.jack if activeActor(self.game).actorType == ActorType.jack else Side.police

    def legalCommands(self) -> dict[int, Command]:
        """Action index -> command, for the side to move."""
        cmds = currentState(self.game).getAvailableCommands(activeActor(self.game))
        return self.encoding.legalActions(self.sideToMove(), cmds)

    def legalActions(self) -> list[int]:
        return sorted(self.legalCommands())

    def observation(self, side: Side) -> dict:
        """The side's observation (the network's input), without the action mask."""
        if side == Side.jack:
            return self.encoding.jackObservation(self.game)
        return self.encoding.policeObservation(self.game)

    def observe(self, side: Side) -> dict:
        """The side's observation and action mask: the legal actions if it's the side to move."""
        legal = self.legalCommands() if side == self.sideToMove() else {}
        return {OBSERVATION: self.observation(side), ACTION_MASK: self.encoding.mask(side, legal)}
