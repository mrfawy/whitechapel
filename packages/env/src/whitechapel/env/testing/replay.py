"""Seeded whole games recorded as they play: every action, every reward, a digest of
every observation, and the outcome. The golden replay test (packages/env/tests/test_golden_games.py)
checks that refactors leave the rules, the random draws, the belief and the encoding
the trained networks read exactly as they were."""

import hashlib
import random

import numpy as np

from whitechapel.env.rl.env import WhitechapelEnv
from whitechapel.env.rl.policies import make
from whitechapel.env.rl.reward_config import RewardConfig
from whitechapel.env.rl.side import Side

GAMES = [  # (seed, Jack, police): whole games, the belief on where the police read it
    (1, "evasive", "heuristic"),
    (2, "shortest_path", "heuristic"),
    (3, "wander", "random"),
    (4, "random", "heuristic"),
]


# the rewards the games were recorded with, every shaper on: the digest pins how each
# reward is computed, whatever weights training uses now (RewardConfig's defaults)
RECORDED_REWARDS = RewardConfig(policeDistance=1.0, gammaPolice=0.997)


def digest(value, h) -> None:
    """Feed an observation (nested dicts of arrays) into a hash, keys in order, values rounded."""
    if isinstance(value, dict):
        for key in sorted(value):
            h.update(key.encode())
            digest(value[key], h)
    else:
        h.update(np.round(np.asarray(value, dtype=np.float64), 6).tobytes())


def replay(seed: int, jack: str, police: str) -> dict:
    jackPolicy, policePolicy = make(Side.jack, jack), make(Side.police, police)
    env = WhitechapelEnv(policeBelief=True, rewardConfig=RECORDED_REWARDS)
    env.reset(seed=seed)
    rng = random.Random(seed)
    for p in (jackPolicy, policePolicy):
        p.startEpisode(rng)
    h = hashlib.sha256()
    actions = []
    for _ in range(5000):
        if all(env.terminations.values()):
            break
        agent = env.agent_selection
        digest(env.observe(agent), h)
        action = (jackPolicy if agent == Side.jack else policePolicy).act(env, rng)
        actions.append(action)
        env.step(action)
        h.update(np.round([env.rewards[Side.jack], env.rewards[Side.police]], 6).tobytes())
    return {
        "seed": seed,
        "jack": jack,
        "police": police,
        "actions": actions,
        "outcome": env.infos[Side.jack]["outcome"].name,
        "digest": h.hexdigest(),
    }
