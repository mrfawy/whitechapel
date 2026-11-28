import random

from rl.common import Side
from rl.env import WhitechapelEnv
from rl.policies import board
from rl.policies.base import Policy


class EvasiveJack(Policy):
    """Only moves that keep his hideout reachable in time. Among those he keeps
    away from officers and tonight's clues, and heads home harder as his spare
    moves run out; coach/alley only with an officer next to him. Declares on
    arrival (no bluffing by staying silent yet)."""

    dangerCap = 4  # officer distance beyond this counts as safe
    cluePenalty = 0.5  # avoid revealed clues
    tokenPenalty = 0.2  # save coach/alley tokens

    def __init__(self):
        super().__init__(Side.jack)

    def act(self, env: WhitechapelEnv, rng: random.Random) -> int:
        legal = env.legalActions()
        enc, tf = env.encoding, env.game.trackingFacade
        if enc.DECLARE in legal:
            return enc.DECLARE
        S = enc.S
        moves = [a for a in legal if a < 3 * S]
        if not moves:
            return rng.choice(legal)
        dist = board.distances(env)
        here, home = tf.getJackLoc().idx, tf.getJackGoal().idx
        left = board.movesLeftAfterThis(env)
        near = board.officerSpots(env)

        def danger(spot: int) -> int:  # spot-steps to the nearest officer, capped
            return min(min((int(dist[spot, s]) for s in near), default=self.dangerCap), self.dangerCap)

        inTime = [a for a in moves if dist[a % S, home] <= left] or moves
        if danger(here) > 0 and not tf.specialMoveTracker.coachInProgress:
            inTime = [a for a in inTime if a < S] or inTime  # tokens only when cornered
        slack = max(left - int(dist[here, home]), 0)
        w = 1 + 4 / (1 + slack)  # head home harder as the spare moves run out
        clues = {loc.idx for loc in tf.publicRecord.cluesTonight}

        def score(a: int) -> float:
            to = a % S
            return (danger(to) - w * dist[to, home]
                    - self.cluePenalty * (to in clues) - self.tokenPenalty * (a >= S))

        rng.shuffle(inTime)  # random among equals
        return max(inTime, key=score)
