import random
from collections.abc import Sequence

from rl.policies.base import Policy
from rl.policies.game_view import GameView


class PolicyMix(Policy):
    """Several policies of one side, one of them per episode, drawn by weight:
    the self-play league's opponent mix (doc/rl-review.md R6.3)."""

    def __init__(self, members: Sequence[Policy], weights: Sequence[float]):
        if not members or len(members) != len(weights):
            raise ValueError("a mix needs members and one weight each")
        sides = {m.side for m in members}
        if len(sides) != 1:
            raise ValueError(f"a mix plays one side, got {sorted(s.value for s in sides)}")
        super().__init__(members[0].side)
        self.members: list[Policy] = list(members)
        total = float(sum(weights))
        self.weights = [w / total for w in weights]
        self.readsBelief = any(m.readsBelief for m in members)
        self.current = self.members[0]

    @property
    def name(self) -> str:
        return f"mix of {len(self.members)}"

    def startEpisode(self, rng: random.Random) -> None:
        self.current = rng.choices(self.members, weights=self.weights)[0]
        self.current.startEpisode(rng)

    def act(self, env: GameView, rng: random.Random) -> int:
        return self.current.act(env, rng)
