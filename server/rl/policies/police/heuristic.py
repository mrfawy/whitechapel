import random

from components.track.actor import Actor
from components.track.actor_type import OFFICERS
from rl.env import WhitechapelEnv
from rl.policies import board
from rl.policies.base import Policy
from rl.side import Side


class HeuristicPolice(Policy):
    """Plays from the belief, as the police may.

    Move: officers in order, each to the legal crossing with the most location
    belief on its adjacent spots, not counting spots covered by officers who moved
    before it this turn. Clues: arrest the most likely adjacent spot if its belief
    is >= `arrestAt`; otherwise search where Jack most likely passed
    (BeliefTracker.visitedShare)."""

    readsBelief = True
    arrestAt = 0.3

    def __init__(self):
        super().__init__(Side.police)

    def act(self, env: WhitechapelEnv, rng: random.Random) -> int:
        legal = env.legalActions()
        enc, tf = env.encoding, env.game.trackingFacade
        S, C = enc.S, enc.C
        bt = tf.beliefTracker
        belief = bt.locBeliefVector()
        cs = board.crossingSpots(env)
        rng.shuffle(legal)  # random among equals

        moves = [a for a in legal if a < C]
        if moves:
            active = tf.getActiveActor().actorType
            before = OFFICERS[: OFFICERS.index(active)] if active in OFFICERS else []
            covered = {s for a in before for s in cs[tf.getPoliceLocation(Actor(actorType=a)).idx]}
            return max(moves, key=lambda c: sum(belief[s] for s in cs[c] if s not in covered))

        arrests = [a for a in legal if a >= C + S]
        if arrests:
            best = max(arrests, key=lambda a: belief[a - C - S])
            if belief[best - C - S] >= self.arrestAt:
                return best
        searches = [a for a in legal if C <= a < C + S]
        if searches:
            visited = bt.visitedShare()
            return max(searches, key=lambda a: visited[a - C])
        return max(arrests, key=lambda a: belief[a - C - S]) if arrests else legal[0]
