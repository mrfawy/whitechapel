from typing import Any, Optional
from ray.rllib.algorithms.ppo.ppo_torch_policy import PPOTorchPolicy


from league.ScoreBoard import ScoreBoard


class Player:
    def __init__(
        self, id, rating: Optional[int] = 1000, state_dict: Optional[Any] = None
    ):
        super(Player, self).__init__()
        self.id: str = id
        if rating:
            self.rating: int = rating
        else:
            self.rating: int = ScoreBoard().getScore(self.id)

        if state_dict:
            self.state_dict = state_dict
        else:
            import league.ModelBank as mb

            self.state_dict = mb.ModelBank().load(self)

    def persist(self):
        import league.ModelBank as mb

        mb.ModelBank().store(self)
        ScoreBoard().storeScore(self.id, self.rating)

    def remove(self):
        import league.ModelBank as mb

        mb.ModelBank().remove(self)
        ScoreBoard().removeScore(self.id)
