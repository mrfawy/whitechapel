"""One side learns, the other is a frozen opponent playing inside the env (R6.3).

Turns the two-agent AEC env into a plain single-agent `gymnasium.Env` for the
learning side. The opponent's turns happen inside `step()`, so the learner only
ever sees its own turns, with the rewards that accumulated since its last action.
"""

import random

import gymnasium
from gymnasium import spaces

from rl.env import WhitechapelEnv
from rl.outcome import Outcome
from rl.policies import Policy, make
from rl.reward_config import RewardConfig
from rl.side import Side


class SingleAgentEnv(gymnasium.Env):
    """fixedSeed: replay the same game every episode (same setup, and the same
    opponent play for the same learner actions). A pipeline check: a working
    learner should master one fixed game quickly (doc/rl-review.md R6.1)."""

    # finished episodes, Jack's wins and arrests since these tallies were last
    # reset; evaluation reads and resets them in the worker processes
    TALLIES = ("finishedEpisodes", "jackWins", "arrests")

    def __init__(
        self,
        side: Side,
        opponent: Policy | None = None,
        fixedSeed: int | None = None,
        singleNight: bool = False,
        rewardConfig: RewardConfig | None = None,
        policeBelief: bool = True,
    ):
        """opponent: any Policy of the other side (rl/policies); default random.
        The other options are WhitechapelEnv's."""
        self.side = Side(side)
        self.opponent = opponent or make(self.side.opponent, "random")
        if self.opponent.side != self.side.opponent:
            raise ValueError(f"opponent {self.opponent} doesn't play {self.side.opponent.value}")
        if self.opponent.readsBelief and not policeBelief:
            raise ValueError(f"{self.opponent} reads the police belief: keep policeBelief=True")
        self.fixedSeed = fixedSeed
        self.finishedEpisodes = 0  # the TALLIES
        self.jackWins = 0
        self.arrests = 0
        self.env = WhitechapelEnv(singleNight=singleNight, rewardConfig=rewardConfig, policeBelief=policeBelief)
        self.observation_space: spaces.Dict = self.env.observation_space(side)
        self.action_space: spaces.Discrete = self.env.action_space(side)
        self.rng = random.Random()

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        if self.fixedSeed is not None:
            seed = self.fixedSeed
        super().reset(seed=seed)
        if seed is not None:
            self.rng.seed(seed)
        self._start(seed)
        # The opponent's opening moves can end the episode before the learner's
        # first decision (one night, police learning: Jack moves first and may step
        # home and declare at once). A gymnasium episode can't be over at reset, so
        # that game counts in the tallies (the learner lost it) and a new one starts.
        while self.env.terminations[self.side]:
            if self.fixedSeed is not None:
                raise RuntimeError(f"fixed game {self.fixedSeed} ends before the learner's first decision")
            self._record(self.env.infos[self.side])
            self._start(self.rng.randrange(2**31))
        return self.env.observe(self.side), self._info()

    def _start(self, seed: int | None):
        self.env.reset(seed=seed)
        self.opponent.startEpisode(self.rng)
        self._opponentPlays()

    def _record(self, end: dict) -> dict:
        """Count a finished episode; its info for the training library."""
        self.finishedEpisodes += 1
        self.jackWins += end["winner"] == Side.jack
        self.arrests += end["outcome"] == Outcome.JACK_ARRESTED
        return self._info(jackWon=end["winner"] == Side.jack, outcome=end["outcome"])

    @staticmethod
    def _info(jackWon: bool = False, outcome: Outcome | None = None) -> dict:
        """A step's info: the same numeric keys on every step (training libraries
        stack infos, and Tianshou treats a missing key as a null value): jack_won
        0/1, and outcome an `Outcome` value once the episode is over, 0 before."""
        return {"jack_won": float(jackWon), "outcome": int(outcome) if outcome is not None else 0}

    def step(self, action):
        self.env.step(int(action))
        self._opponentPlays()
        reward = self.env._cumulative_rewards[self.side]
        done = self.env.terminations[self.side]
        info = self._record(self.env.infos[self.side]) if done else self._info()
        return self.env.observe(self.side), reward, done, False, info

    def close(self):
        self.env.close()

    def _opponentPlays(self):
        while not self.env.terminations[self.side] and self.env.agent_selection != self.side:
            self.env.step(self.opponent.act(self.env, self.rng))
