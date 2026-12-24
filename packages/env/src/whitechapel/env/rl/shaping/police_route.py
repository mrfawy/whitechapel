from whitechapel.env.engine import Engine
from whitechapel.env.rl.shaping import terms
from whitechapel.env.rl.shaping.shaper import Shaper
from whitechapel.env.rl.shaping.shaper_registry import SHAPERS
from whitechapel.env.rl.side import Side


@SHAPERS.register(Side.police, "route")
class PoliceRoute(Shaper):
    """Police: phi = -the nearest officer's distance to Jack's shortest way home,
    alone: the term of today's pursuit that best predicts a night's outcome
    (doc/stalled-learning.md, "formation potentials"). The police never see the
    route, so they collect it by standing across where the belief says it runs."""

    def scaleFactor(self) -> float:
        # its weight in the pursuit shaper; its formula moves about 0.011 a police decision, so ~0.003 at this scale
        return 0.25

    def formula(self, game: Engine) -> float:
        return -terms.officerDistanceToRoute(game)
