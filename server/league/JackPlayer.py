import league.Player as p

from uuid import uuid4


class JackPlayer(p.Player):
    # create a similar model with new ID
    def clone(self):
        cloneId = str(uuid4())
        clonedPlayer = JackPlayer(cloneId, self.rating, self.state_dict)
        return clonedPlayer
