from components.track.actor import Actor
from components.track.actor_type import ActorType
from game import Game
from rl.encoding import Encoding
from rl.side import Side


class PolicyView:
    """What a policy reads from a game (`rl/policies`: `game`, `encoding`,
    `legalActions()`, `observe(side)`), over a session's own game instead of the
    RL env, so policies play and suggest exactly as in training."""

    def __init__(self, game: Game, encoding: Encoding):
        self.game = game
        self.encoding = encoding

    @property
    def agent_selection(self) -> Side:
        actor = self.game.trackingFacade.getActiveActor()
        return Side.jack if actor.actorType == ActorType.jack else Side.police

    def legalCommands(self) -> dict[int, object]:
        """Action index -> command, for the side to move."""
        tf = self.game.trackingFacade
        cmds = self.game.fsm.currentState.getAvailableCommands(Actor(actorType=tf.getActiveActor().actorType))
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
        return {"observation": obs, "action_mask": self.encoding.mask(side, legal)}
