from whitechapel.env.engine import Engine
from whitechapel.env.rl.shaping import terms
from whitechapel.env.rl.shaping.shaper import Shaper
from whitechapel.env.rl.shaping.shaper_registry import SHAPERS
from whitechapel.env.rl.side import Side


@SHAPERS.register(Side.jack, "home")
class JackHome(Shaper):
    """Jack: phi = -his distance home, so every step towards his hideout is
    rewarded at once. Jack's shaping by default."""

    def scaleFactor(self) -> float:
        return 1.0  # 0.1 was too weak to guide his exploration (stage 0)

    def formula(self, game: Engine) -> float:
        return -terms.jackDistanceHome(game)
