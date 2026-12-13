from whitechapel.core.observation_keys import ACTION_MASK, OBSERVATION
from whitechapel.env.commands.command import Command
from whitechapel.env.components.track.actor_type import ActorType
from whitechapel.env.game import Game
from whitechapel.env.rl.encoding import Encoding
from whitechapel.env.rl.game_facts import activeActor, currentState
from whitechapel.env.rl.side import Side


class PolicyView:
    """What a policy reads from a game (`env/rl/policies`: `game`, `encoding`,
    `legalActions()`, `observe(side)`), over a session's own game instead of the
    RL env, so policies play and suggest exactly as in training."""

    def __init__(self, game: Game, encoding: Encoding):
        self.game = game
        self.encoding = encoding

    @property
    def agent_selection(self) -> Side:
        return Side.jack if activeActor(self.game).actorType == ActorType.jack else Side.police

    def legalCommands(self) -> dict[int, Command]:
        """Action index -> command, for the side to move."""
        cmds = currentState(self.game).getAvailableCommands(activeActor(self.game))
        return self.encoding.legalActions(self.agent_selection, cmds)

    def legalActions(self) -> list[int]:
        return sorted(self.legalCommands())

    def observe(self, side: Side):
        obs = (
            self.encoding.jackObservation(self.game)
            if side == Side.jack
            else self.encoding.policeObservation(self.game)
        )
        legal = self.legalCommands() if side == self.agent_selection else {}
        return {OBSERVATION: obs, ACTION_MASK: self.encoding.mask(side, legal)}
