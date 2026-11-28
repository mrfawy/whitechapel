"""One side learns, the other is a frozen opponent playing inside the env (R6.3).

Turns the two-agent AEC env into a plain single-agent `gymnasium.Env` for the
learning side. The opponent's turns happen inside `step()`, so the learner only
ever sees its own turns, with the rewards that accumulated since its last action.
"""

import random
from typing import Optional

import gymnasium
import numpy as np

from rl.outcome import Outcome
from rl.side import Side
from rl.env import WhitechapelEnv
from rl.policies import Policy, make

# info carries the same numeric keys on every step (training libraries stack infos,
# and Tianshou treats a missing key as a null value): jack_won 0/1, and outcome =
# an `Outcome` value once the episode is over, 0 before


class SingleAgentEnv(gymnasium.Env):
    """fixedSeed: replay the same game every episode (same setup, and the same
    opponent play for the same learner actions). A pipeline check: a working
    learner should master one fixed game quickly (doc/rl-review.md R6.1)."""

    def __init__(
        self,
        side: Side,
        opponent: Optional[Policy] = None,
        fixedSeed: Optional[int] = None,
        **envKwargs,
    ):
        """opponent: any Policy of the other side (rl/policies); default random."""
        self.side = Side(side)
        self.opponent = opponent or make(self.side.opponent, "random")
        if self.opponent.side != self.side.opponent:
            raise ValueError(f"opponent {self.opponent} doesn't play {self.side.opponent.value}")
        if self.opponent.readsBelief and not envKwargs.get("police_belief", True):
            raise ValueError(f"{self.opponent} reads the police belief: keep police_belief=True")
        self.fixedSeed = fixedSeed
        # finished episodes, Jack wins and arrests since these counters were last
        # reset; evaluation reads them from the worker processes (get_env_attr)
        self.finishedEpisodes = 0
        self.jackWins = 0
        self.arrests = 0
        self.env = WhitechapelEnv(**envKwargs)
        self.observation_space = self.env.observation_space(side)
        self.action_space = self.env.action_space(side)
        self.rng = random.Random()

    def reset(self, *, seed: Optional[int] = None, options: Optional[dict] = None):
        if self.fixedSeed is not None:
            seed = self.fixedSeed
        super().reset(seed=seed)
        if seed is not None:
            self.rng.seed(seed)
        self.env.reset(seed=seed)
        self.opponent.startEpisode(self.rng)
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
            info = {"jack_won": float(end["winner"] == Side.jack), "outcome": int(end["outcome"])}
            self.finishedEpisodes += 1
            self.jackWins += end["winner"] == Side.jack
            self.arrests += end["outcome"] == Outcome.JACK_ARRESTED
        return self.env.observe(self.side), reward, done, False, info

    def _opponentPlays(self):
        while not self.env.terminations[self.side] and self.env.agent_selection != self.side:
            self.env.step(self.opponent.act(self.env, self.rng))
