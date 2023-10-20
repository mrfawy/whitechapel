from cust_env.league.Player import Player

from uuid import uuid4


class PolicePlayer(Player):
    # create a similar model with new ID
    def clone(self):
        cloneId = str(uuid4())
        clonedPlayer = PolicePlayer(cloneId, self.rating, self.policy)
        return clonedPlayer
