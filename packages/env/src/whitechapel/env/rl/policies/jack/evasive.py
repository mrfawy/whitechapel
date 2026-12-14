import random

from whitechapel.core.policy_registry import POLICIES
from whitechapel.env.components.graph.board_loader import loadBoard
from whitechapel.env.components.track.move_kind import MoveKind
from whitechapel.env.rl.game_facts import hideoutSpot, jackSpot
from whitechapel.env.rl.policies import board
from whitechapel.env.rl.policies.game_view import GameView
from whitechapel.env.rl.policies.jack.scripted_jack import ScriptedJack
from whitechapel.env.rl.side import Side


@POLICIES.register(Side.jack, "evasive")
class EvasiveJack(ScriptedJack):
    """Only moves that keep his hideout reachable in time. Among those he keeps
    away from officers and tonight's clues, and heads home harder as his spare
    moves run out; coach/alley only with an officer next to him. Declares on
    arrival (no bluffing by staying silent yet)."""

    dangerCap = 4  # officer distance beyond this counts as safe
    cluePenalty = 0.5  # avoid revealed clues
    tokenPenalty = 0.2  # save coach/alley tokens
    homeUrgency = 4  # how much harder he heads home as his spare moves run out

    def chooseMove(self, env: GameView, rng: random.Random, moves: list[int], legal: list[int]) -> int:
        actions, dist = env.encoding.jack, loadBoard().spotDistances
        here, home = jackSpot(env.game), hideoutSpot(env.game)
        left = board.movesLeftAfterThis(env)
        near = board.officerSpots(env)
        candidates = self._candidates(env, moves, left, near)
        w = 1 + self.homeUrgency / (1 + max(left - int(dist[here, home]), 0))  # home harder as spare moves run out
        clues = {loc.idx for loc in env.game.trackingFacade.publicRecord.cluesTonight}

        def score(a: int) -> float:
            to, token = actions.moveSpot(a), actions.moveKind(a) != MoveKind.normal
            return (
                self._danger(to, near)
                - w * dist[to, home]
                - self.cluePenalty * (to in clues)
                - self.tokenPenalty * token
            )

        rng.shuffle(candidates)  # random among equals
        return max(candidates, key=score)

    def _candidates(self, env: GameView, moves: list[int], left: int, near: list[int]) -> list[int]:
        """The moves that keep his hideout reachable in time (all of them if none
        does), normal moves only unless an officer is next to him."""
        actions, dist = env.encoding.jack, loadBoard().spotDistances
        here, home = jackSpot(env.game), hideoutSpot(env.game)
        inTime = [a for a in moves if dist[actions.moveSpot(a), home] <= left] or moves
        if self._danger(here, near) > 0 and not env.game.trackingFacade.coachInProgress():  # tokens only when cornered
            return [a for a in inTime if actions.moveKind(a) == MoveKind.normal] or inTime
        return inTime

    def _danger(self, spot: int, near: list[int]) -> int:
        """Spot-steps from `spot` to the nearest officer, capped at dangerCap."""
        dist = loadBoard().spotDistances
        return min(min((int(dist[spot, s]) for s in near), default=self.dangerCap), self.dangerCap)
