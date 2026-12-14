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
        enc, trackingFacade = env.encoding, env.game.trackingFacade
        dist = loadBoard().spotDistances
        here, home = jackSpot(env.game), hideoutSpot(env.game)
        left = board.movesLeftAfterThis(env)
        near = board.officerSpots(env)

        def danger(spot: int) -> int:  # spot-steps to the nearest officer, capped
            return min(min((int(dist[spot, s]) for s in near), default=self.dangerCap), self.dangerCap)

        inTime = [a for a in moves if dist[enc.jack.moveSpot(a), home] <= left] or moves
        if danger(here) > 0 and not trackingFacade.coachInProgress():
            # tokens only when cornered
            inTime = [a for a in inTime if enc.jack.moveKind(a) == MoveKind.normal] or inTime
        slack = max(left - int(dist[here, home]), 0)
        w = 1 + self.homeUrgency / (1 + slack)  # head home harder as the spare moves run out
        clues = {loc.idx for loc in trackingFacade.publicRecord.cluesTonight}

        def score(a: int) -> float:
            to, token = enc.jack.moveSpot(a), enc.jack.moveKind(a) != MoveKind.normal
            return danger(to) - w * dist[to, home] - self.cluePenalty * (to in clues) - self.tokenPenalty * token

        rng.shuffle(inTime)  # random among equals
        return max(inTime, key=score)
