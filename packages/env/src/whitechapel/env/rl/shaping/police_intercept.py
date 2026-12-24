from whitechapel.env.engine import Engine
from whitechapel.env.rl.shaping import terms
from whitechapel.env.rl.shaping.shaper import Shaper
from whitechapel.env.rl.shaping.shaper_registry import SHAPERS
from whitechapel.env.rl.side import Side


@SHAPERS.register(Side.police, "intercept")
class PoliceIntercept(Shaper):
    """Police: phi = whether the formation can cut every way home ahead of Jack
    (terms.interception). Measured in doc/stalled-learning.md ("formation
    potentials")."""

    def scaleFactor(self) -> float:
        # matched to the route shaper's movement (doc/stalled-learning.md): the route's formula moves about 0.011 a
        # police decision, ~0.003 at its 0.25; the interception's moves about 0.014, so 0.2 gives it the same ~0.003
        return 0.2

    def formula(self, game: Engine) -> float:
        return terms.interception(game)
