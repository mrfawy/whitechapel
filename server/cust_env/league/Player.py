from typing import Optional

from tianshou.policy import BasePolicy
import cust_env.ModelBank as mb

from uuid import uuid4

from cust_env.league.ScoreBoard import ScoreBoard


class Player:
    def __init__(
        self, id, rating: Optional[int] = 1000, policy: Optional[BasePolicy] = None
    ):
        super(Player, self).__init__()
        self.id: str = id
        self.modelBank = mb.ModelBank()
        self.scoreBoard = ScoreBoard()
        if rating:
            self.rating: int = rating
        else:
            self.rating: int = self.scoreBoard.getScore(self.id)

        if policy:
            self.policy = policy
        else:
            self.policy = self.modelBank.loadPlayer(self)

    def persist(self):
        self.modelBank.storePlayer(self)
        self.scoreBoard.storeScore(self.id, self.rating)

    def remove(self):
        self.modelBank.removePlayer(self)
        self.scoreBoard.removeScore(self.id)


class JackPlayer(Player):
    # create a similar model with new ID
    def clone(self):
        cloneId = str(uuid4())
        clonedPlayer = JackPlayer(cloneId, self.rating, self.policy)
        return clonedPlayer


class PolicePlayer(Player):
    # create a similar model with new ID
    def clone(self):
        cloneId = str(uuid4())
        clonedPlayer = PolicePlayer(cloneId, self.rating, self.policy)
        return clonedPlayer
