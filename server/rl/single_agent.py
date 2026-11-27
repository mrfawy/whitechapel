"""One side learns, the other is a frozen opponent playing inside the env (R6.3).

Turns the two-agent AEC env into a plain single-agent `gymnasium.Env` for the
learning side. The opponent's turns happen inside `step()`, so the learner only
ever sees its own turns, with the rewards that accumulated since its last action.
"""

import random
from typing import Callable, Optional

import gymnasium
import numpy as np

from rl.env import WhitechapelEnv

# opponent(env, agent, rng) -> action. It asks the env for what it needs:
# env.observe(agent) for a trained network, or just env.legalActions() if random.
Opponent = Callable[[WhitechapelEnv, str, random.Random], int]

# info carries the same numeric keys on every step (training libraries stack infos,
# and Tianshou treats a missing key as a null value)
OUTCOMES = ["", "jack_escaped", "jack_arrested", "jack_out_of_moves", "jack_escaped_night"]


def randomOpponent(env: WhitechapelEnv, agent: str, rng: random.Random) -> int:
    return rng.choice(env.legalActions())


class SingleAgentEnv(gymnasium.Env):
    def __init__(self, side: str, opponent: Opponent = randomOpponent, **envKwargs):
        assert side in ("jack", "police")
        self.side = side
        self.opponent = opponent
        self.env = WhitechapelEnv(**envKwargs)
        self.observation_space = self.env.observation_space(side)
        self.action_space = self.env.action_space(side)
        self.rng = random.Random()

    def reset(self, *, seed: Optional[int] = None, options: Optional[dict] = None):
        super().reset(seed=seed)
        if seed is not None:
            self.rng.seed(seed)
        self.env.reset(seed=seed)
        self._opponentPlays()
        return self.env.observe(self.side), {"jack_won": 0.0, "outcome": 0}

    def step(self, action):
        self.env.step(int(action))
        self._opponentPlays()
        reward = self.env._cumulative_rewards[self.side]
        done = self.env.terminations[self.side]
        info = {"jack_won": 0.0, "outcome": 0}
        if done:
            end = self.env.infos[self.side]
            info = {"jack_won": float(end["winner"] == "jack"), "outcome": OUTCOMES.index(end["outcome"])}
        return self.env.observe(self.side), reward, done, False, info

    def _opponentPlays(self):
        while not self.env.terminations[self.side] and self.env.agent_selection != self.side:
            self.env.step(self.opponent(self.env, self.env.agent_selection, self.rng))
