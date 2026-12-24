from whitechapel.env.engine import Engine
from whitechapel.env.rl.shaping import terms
from whitechapel.env.rl.shaping.shaper import Shaper
from whitechapel.env.rl.shaping.shaper_registry import SHAPERS
from whitechapel.env.rl.side import Side

# the terms' weights, relative to each other (doc/rl-review.md R5): closing in on Jack and standing across his
# way home guide the moves; the belief terms reward searches that tell the police something, without making
# clue counts the goal (a clue bonus can be farmed), the hideout's least, since it pays across nights
TO_JACK, TO_ROUTE, BELIEF_AT_JACK, BELIEF_AT_HIDEOUT = 0.25, 0.25, 0.1, 0.05


@SHAPERS.register(Side.police, "pursuit")
class PolicePursuit(Shaper):
    """Police: phi = -the nearest officer's distance to Jack, -its distance to his
    way home, and the log beliefs at his spot and at his hideout, weighted.
    The police's shaping by default. On a game that tracks no belief, its
    belief terms are 0."""

    def scaleFactor(self) -> float:
        # a night's shaping adds up to zero, so even at the outcome's size it can't outweigh it (at 1.0 with
        # gamma 0.997, fast3's distance shaping paid for lost games); the terms' weights set its size
        return 1.0

    def formula(self, game: Engine) -> float:
        # in this order, the order its terms were first summed in: the golden games hash its rewards
        return (
            TO_JACK * -terms.officerDistanceToJack(game)
            + TO_ROUTE * -terms.officerDistanceToRoute(game)
            + BELIEF_AT_JACK * terms.beliefAtJack(game)
            + BELIEF_AT_HIDEOUT * terms.beliefAtHideout(game)
        )
