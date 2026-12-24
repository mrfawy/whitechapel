from whitechapel.env.engine import Engine
from whitechapel.env.rl.shaping import terms
from whitechapel.env.rl.shaping.shaper import Shaper
from whitechapel.env.rl.shaping.shaper_registry import SHAPERS
from whitechapel.env.rl.side import Side


@SHAPERS.register(Side.police, "block")
class PoliceBlock(Shaper):
    """Police: phi = P_block, whether the whole formation has cut Jack off from
    home with every officer frozen where it stands (terms.blocked). Measured in
    doc/stalled-learning.md ("formation potentials")."""

    def scaleFactor(self) -> float:
        # matched to the route shaper's movement (doc/stalled-learning.md): the route's formula moves about 0.011 a
        # police decision, ~0.003 at its 0.25; P_block's moves about 0.005, so 0.5 gives it the same ~0.003
        return 0.5

    def formula(self, game: Engine) -> float:
        return terms.blocked(game)
