from whitechapel.env.engine import Engine
from whitechapel.env.rl.shaping.shaper import Shaper
from whitechapel.env.rl.shaping.shaper_registry import SHAPERS
from whitechapel.env.rl.side import Side


@SHAPERS.register(Side.jack, "none")
@SHAPERS.register(Side.police, "none")
class NoShaping(Shaper):
    """Either side: phi = 0, no shaping; the side learns from the outcomes alone."""

    def scaleFactor(self) -> float:
        return 1.0  # nothing to scale

    def formula(self, game: Engine) -> float:
        return 0.0
