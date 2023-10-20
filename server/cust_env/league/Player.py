from typing import Optional

from tianshou.policy import BasePolicy
import cust_env.ModelBank as mb

from uuid import uuid4


class Player:
    def __init__(self, id, rating=1000, policy: Optional[BasePolicy] = None):
        super(Player, self).__init__()
        self.id = id
        self.rating = rating
        self.modelBank = mb.ModelBank()
        if policy:
            self.policy = policy
        else:
            self.policy = self.modelBank.loadPlayer(self)

    def persist(self):
        self.modelBank.storePlayer(self)

    def remove(self):
        self.modelBank.removePlayer(self)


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
