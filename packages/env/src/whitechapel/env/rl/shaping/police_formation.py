from whitechapel.env.engine import Engine
from whitechapel.env.rl.shaping import terms
from whitechapel.env.rl.shaping.shaper import Shaper
from whitechapel.env.rl.shaping.shaper_registry import SHAPERS
from whitechapel.env.rl.side import Side

# the terms' weights, so each pulls about as hard: P_block moves ~0.005 a police decision, P_arrest ~0.043
# (doc/stalled-learning.md, "formation potentials"), so blocking weighs ~8.6 times arresting
BLOCK_WEIGHT = 0.9
ARREST_WEIGHT = 0.1


@SHAPERS.register(Side.police, "formation")
class PoliceFormation(Shaper):
    """Police: how well the whole formation is placed to win the night, by
    blocking Jack's way home or arresting him: BLOCK_WEIGHT * P_block (has it
    cut him off from home, every officer frozen where it stands: terms.blocked)
    + ARREST_WEIGHT * P_arrest (the share of his next spots an officer can reach
    to arrest him there: terms.arrestCoverage). Every officer counts, not only
    the nearest one."""

    def scaleFactor(self) -> float:
        # matched to pursuit, today's shaping: on fast4's generation 6 police against Jack's Nash mix (100 games),
        # pursuit moves about 0.0133 a police decision and this formula about 0.0040, so 3.3 pulls as hard
        return 3.3

    def formula(self, game: Engine) -> float:
        return BLOCK_WEIGHT * terms.blocked(game) + ARREST_WEIGHT * terms.arrestCoverage(game)
