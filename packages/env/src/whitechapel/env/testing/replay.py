"""Seeded whole games recorded as they play: every action, every reward, a digest of
every observation, and the outcome. The golden replay test (packages/env/tests/test_golden_games.py)
checks that refactors leave the rules, the random draws, the belief and the encoding
the trained networks read exactly as they were."""

import hashlib
import random

import numpy as np

from whitechapel.core.policy_registry import POLICIES
from whitechapel.core.testing.bounded import steps
from whitechapel.env.rl.env import MAX_STEPS, WhitechapelEnv
from whitechapel.env.rl.side import Side

GAMES = [  # (seed, Jack, police): whole games, the belief on where the police read it
    (1, "evasive", "heuristic"),
    (2, "shortest_path", "heuristic"),
    (3, "wander", "random"),
    (4, "random", "heuristic"),
]


def digest(value, h) -> None:
    """Feed an observation (nested dicts of arrays) into a hash, keys in order, values rounded."""
    if isinstance(value, dict):
        for key in sorted(value):
            h.update(key.encode())
            digest(value[key], h)
    else:
        h.update(np.round(np.asarray(value, dtype=np.float64), 6).tobytes())


def replay(seed: int, jack: str, police: str) -> dict:
    jackPolicy, policePolicy = POLICIES.make(Side.jack, jack), POLICIES.make(Side.police, police)
    env = WhitechapelEnv()
    env.reset(seed=seed)
    rng = random.Random(seed)
    for p in (jackPolicy, policePolicy):
        p.startEpisode(rng)
    h = hashlib.sha256()
    actions = []
    for _ in steps(MAX_STEPS + 1):  # the env refuses a game longer than MAX_STEPS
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
