"""How an episode ended (core/episode_end.py): a win, or a draw that counts half."""

from thoth.core.episode_end import EpisodeEnd
from toychase.tictactoe_side import TicTacToeSide

CROSS, NOUGHT = TicTacToeSide.cross, TicTacToeSide.nought


def test_a_draw_scores_half_for_either_side_and_pays_no_outcome():
    drawn, won = EpisodeEnd(None), EpisodeEnd(CROSS)
    assert drawn.score(CROSS) == drawn.score(NOUGHT) == 0.5
    assert drawn.outcomeSign(CROSS) == drawn.outcomeSign(NOUGHT) == 0.0
    assert (won.score(CROSS), won.score(NOUGHT), won.outcomeSign(CROSS), won.outcomeSign(NOUGHT)) == (1, 0, 1, -1)
