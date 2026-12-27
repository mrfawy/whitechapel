import random

from connectfour.connect_four_env import ConnectFourEnv
from connectfour.connect_four_side import ConnectFourSide
from connectfour.negamax import columnScores
from thoth.core.policy_registry import POLICIES
from thoth.core.scripted_policy import ScriptedPolicy


@POLICIES.register(ConnectFourSide.red, "searcher")
@POLICIES.register(ConnectFourSide.yellow, "searcher")
class SearcherBot(ScriptedPolicy[ConnectFourEnv]):
    """A few moves of search, for either seat alike, from its own board
    (negamax.py): the drop that scores best after `depth` more drops of
    alpha-beta, a position at the horizon scored by its threat cells; ties
    drawn from `rng`."""

    depth = 3  # drops searched after its own: four in all, a few hundredths of a second a move

    def act(self, env: ConnectFourEnv, rng: random.Random) -> int:
        scores = columnScores(env.sideView(env.sideToMove()).board, self.depth)
        best = max(scores.values())
        return rng.choice([column for column, value in scores.items() if value == best])
