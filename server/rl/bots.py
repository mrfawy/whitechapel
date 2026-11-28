"""Scripted policies (doc/rl-review.md R6.2), switchable by name.

A bot is a function `bot(env, agent, rng) -> action`, the same `Opponent` shape the
single-agent wrapper takes (rl/single_agent.py). Bots only use what their side
knows: Jack his own location and hideout, the police the public board.

    from rl.bots import bot
    SingleAgentEnv(Side.jack, opponent=bot(Side.police, "random"))

or `--police random` / `--jack shortest_path` on the training scripts.

Jack bots
  random         any legal action
  shortest_path  heads straight home by normal moves (alley/coach only when no
                 normal move gets closer) and declares the moment he can
  wander         random normal moves while he has moves to spare, then
                 shortest_path; a Jack that hides where he's going
  evasive        only moves that keep his hideout reachable; among those, keeps
                 away from officers and revealed clues and heads home harder as
                 his spare moves run out; coach/alley only with an officer next
                 to him; declares on arrival

Police bots
  random         any legal action
  heuristic      reads the belief (as police may): each officer moves to the
                 crossing with the most location belief on its adjacent spots,
                 not counting spots covered by officers who moved before it; then
                 arrests a spot with belief >= 0.3, or else searches where Jack
                 most likely passed (BeliefTracker.visitedShare)
"""

import random
from functools import lru_cache
from typing import Callable, Dict, List, Tuple

from commands.PoliceCommands import PoliceActor
from components.track.BeliefTracker import _distances
from rl.common import Side
from rl.encoding import OFFICERS
from rl.env import WhitechapelEnv

Bot = Callable[[WhitechapelEnv, Side, random.Random], int]


def randomBot(env: WhitechapelEnv, agent: Side, rng: random.Random) -> int:
    return rng.choice(env.legalActions())


def _jackHome(env: WhitechapelEnv, rng: random.Random, legal) -> int:
    """Closest legal destination to the hideout; normal moves win ties."""
    S, tf = env.encoding.S, env.game.trackingFacade
    dist = _distances(env.game.graphFacade)
    home = tf.getJackGoal().idx
    moves = [a for a in legal if a < 3 * S]
    rng.shuffle(moves)  # random among equals
    return min(moves, key=lambda a: (dist[a % S, home], a // S))


def shortestPathJack(env: WhitechapelEnv, agent: Side, rng: random.Random) -> int:
    legal = env.legalActions()
    if env.encoding.DECLARE in legal:
        return env.encoding.DECLARE
    if not any(a < 3 * env.encoding.S for a in legal):
        return rng.choice(legal)
    return _jackHome(env, rng, legal)


def wanderJack(env: WhitechapelEnv, agent: Side, rng: random.Random, slack: int = 0) -> int:
    legal = env.legalActions()
    S, tf = env.encoding.S, env.game.trackingFacade
    if env.encoding.DECLARE in legal:
        return env.encoding.DECLARE
    normal = [a for a in legal if a < S]
    if not normal:
        return shortestPathJack(env, agent, rng)
    dist = _distances(env.game.graphFacade)
    left = tf.moveTracker.maxMoves - tf.moveTracker.currentMove - 1  # after this move
    if left > dist[tf.getJackLoc().idx, tf.getJackGoal().idx] + slack:
        return rng.choice(normal)
    return _jackHome(env, rng, legal)


@lru_cache(maxsize=1)
def _crossingSpots(gf) -> Tuple[List[int], ...]:
    """Per crossing idx, the idx of its adjacent spots (the board never changes)."""
    return tuple([s.idx for s in gf.adjSpots(c)] for c in gf.getAllCrossings())


def _officerSpots(env: WhitechapelEnv) -> List[int]:
    """Spots next to any officer (police positions are public)."""
    cs = _crossingSpots(env.game.graphFacade)
    return sorted({s for loc in env.game.trackingFacade.getAllPoliceLocations() for s in cs[loc.idx]})


def evasiveJack(env: WhitechapelEnv, agent: Side, rng: random.Random) -> int:
    legal = env.legalActions()
    enc, tf = env.encoding, env.game.trackingFacade
    if enc.DECLARE in legal:
        return enc.DECLARE
    S = enc.S
    moves = [a for a in legal if a < 3 * S]
    if not moves:
        return rng.choice(legal)
    dist = _distances(env.game.graphFacade)
    here, home = tf.getJackLoc().idx, tf.getJackGoal().idx
    left = tf.moveTracker.maxMoves - tf.moveTracker.currentMove - 1  # after this move
    near = _officerSpots(env)

    def danger(spot: int) -> int:  # spot-steps to the nearest officer, capped
        return min(min((int(dist[spot, s]) for s in near), default=4), 4)

    inTime = [a for a in moves if dist[a % S, home] <= left] or moves
    if danger(here) > 0 and not tf.specialMoveTracker.coachInProgress:
        inTime = [a for a in inTime if a < S] or inTime  # tokens only when cornered
    slack = max(left - int(dist[here, home]), 0)
    w = 1 + 4 / (1 + slack)  # head home harder as the spare moves run out
    clues = {loc.idx for loc in tf.publicRecord.cluesTonight}

    def score(a: int) -> float:
        to = a % S
        return danger(to) - w * dist[to, home] - 0.5 * (to in clues) - 0.2 * (a >= S)

    rng.shuffle(inTime)  # random among equals
    return max(inTime, key=score)


def heuristicPolice(env: WhitechapelEnv, agent: Side, rng: random.Random) -> int:
    legal = env.legalActions()
    enc, tf = env.encoding, env.game.trackingFacade
    S, C = enc.S, enc.C
    bt = tf.beliefTracker
    belief = bt.locBeliefVector()
    cs = _crossingSpots(env.game.graphFacade)
    rng.shuffle(legal)  # random among equals

    moves = [a for a in legal if a < C]
    if moves:
        # spots already covered by the officers who moved before this one (1..5)
        active = tf.getActiveActor().actorType
        before = OFFICERS[: OFFICERS.index(active)] if active in OFFICERS else []
        covered = {s for a in before for s in cs[tf.getPoliceLocation(PoliceActor(actorType=a)).idx]}
        return max(moves, key=lambda c: sum(belief[s] for s in cs[c] if s not in covered))

    arrests = [a for a in legal if a >= C + S]
    if arrests:
        best = max(arrests, key=lambda a: belief[a - C - S])
        if belief[best - C - S] >= 0.3:
            return best
    searches = [a for a in legal if C <= a < C + S]
    if searches:
        visited = bt.visitedShare()
        return max(searches, key=lambda a: visited[a - C])
    return max(arrests, key=lambda a: belief[a - C - S]) if arrests else legal[0]


# bots by side, then by the name used on the command line
BOTS: Dict[Side, Dict[str, Bot]] = {
    Side.jack: {
        "random": randomBot,
        "shortest_path": shortestPathJack,
        "wander": wanderJack,
        "evasive": evasiveJack,
    },
    Side.police: {"random": randomBot, "heuristic": heuristicPolice},
}


# police bots that never read the belief: playing Jack against them, the env can
# switch belief tracking off (police_belief=False, ~12x faster). Add a bot here
# only if it doesn't touch the belief; the env raises if one does.
BELIEF_FREE_POLICE = {"random"}


def bot(side: Side, name: str) -> Bot:
    bots = BOTS[Side(side)]
    if name not in bots:
        raise ValueError(f"no {Side(side).value} bot {name!r}; choose from {sorted(bots)}")
    return bots[name]
