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

Police bots
  random         any legal action
"""

import random
from typing import Callable, Dict

from components.track.BeliefTracker import _distances
from rl.common import Side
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


# bots by side, then by the name used on the command line
BOTS: Dict[Side, Dict[str, Bot]] = {
    Side.jack: {"random": randomBot, "shortest_path": shortestPathJack, "wander": wanderJack},
    Side.police: {"random": randomBot},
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
