from dataclasses import dataclass

from thoth.core.side import Side
from thoth.core.turn_based_env import TurnBasedEnv
from thoth.telemetry.decision_row import DecisionRow
from thoth.telemetry.game_row import GameRow


@dataclass(frozen=True)
class Position:
    """One decision of a traced game, played again to it: the game's row, the
    decision's row (its recorded move among them), the side to move, and the
    game's env before the move, where the game or a player can be asked about
    it. The env is the replay's one env, stepped on to the next position: it
    holds this position only until then."""

    game: GameRow
    decision: DecisionRow
    side: Side
    env: TurnBasedEnv
