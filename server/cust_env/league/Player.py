from typing import Optional

from tianshou.policy import BasePolicy
import cust_env.ModelBank as mb


from cust_env.league.ScoreBoard import ScoreBoard


class Player:
    def __init__(
        self, id, rating: Optional[int] = 1000, policy: Optional[BasePolicy] = None
    ):
        super(Player, self).__init__()
        self.id: str = id
        self.modelBank = mb.ModelBank()
        if rating:
            self.rating: int = rating
        else:
            self.rating: int = ScoreBoard().getScore(self.id)

        if policy:
            self.policy = policy
        else:
            self.policy = self.modelBank.loadPlayer(self)

    def persist(self):
        self.modelBank.storePlayer(self)
        ScoreBoard().storeScore(self.id, self.rating)

    def remove(self):
        self.modelBank.removePlayer(self)
        ScoreBoard().removeScore(self.id)
