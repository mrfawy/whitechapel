from cust_env.league.Player import Player

from uuid import uuid4


class JackPlayer(Player):
    # create a similar model with new ID
    def clone(self):
        cloneId = str(uuid4())
        clonedPlayer = JackPlayer(cloneId, self.rating, self.policy)
        return clonedPlayer
