"""One side learns, the other is a frozen opponent playing inside the env (doc/rl-review.md R6.3).

Turns a game's two-sided AEC env into a plain single-agent `gymnasium.Env` for
the learning side. The opponent (a mix of the run's opponents, one drawn per
game) plays its turns inside `step()`, so the learner only ever sees its own
turns, with the rewards that accumulated since its last action.
"""

import random

import gymnasium
from gymnasium import spaces
from pettingzoo import AECEnv

from whitechapel.core.episode_end import EpisodeEnd
from whitechapel.core.game import Game
from whitechapel.core.observation_keys import EPISODE_END
from whitechapel.core.side import Side
from whitechapel.train.env_settings import EnvSettings
from whitechapel.train.policy_mix import PolicyMix
from whitechapel.train.tally import Tally


class SingleAgentEnv(gymnasium.Env):
    """The game's env runs what the learner's observation and the opponent read
    (`Game.observationReads`, `Policy.reads`), and no more.

    fixedSeed: replay the same game every episode (same setup, and the same
    opponent play for the same learner actions). A pipeline check: a working
    learner should master one fixed game quickly (doc/rl-review.md R6.1).

    `tallies` count the finished episodes since they were last replaced, one
    for each opponent of the mix in its order, and `tally` all of them
    together; evaluation replaces and reads them in the worker processes.

    `env` is the game's env, which the players read and act on; `moves` is
    what its resets and moves go through: the env itself, or a wrapper that
    watches them (a recorder of its games: train/traced_single_agent_env.py)."""

    def __init__(
        self,
        game: Game,
        side: Side,
        opponent: PolicyMix,
        settings: EnvSettings,
    ):
        self.game, self.side, self.opponent = game, side, opponent
        if opponent.side != side.opponent:
            raise ValueError(f"opponent {opponent} doesn't play {side.opponent.value}")
        self.fixedSeed = settings.fixedSeed
        self.tallies = [Tally() for _ in opponent.members]
        self.env = game.env(settings.episode, game.observationReads(side) | opponent.reads, settings.rewards)
        self.moves: AECEnv = self.env
        observations, actions = self.env.observation_space(side), self.env.action_space(side)
        if not isinstance(observations, spaces.Dict) or not isinstance(actions, spaces.Discrete):
            raise ValueError(f"{game.name}'s learners need dict observations and discrete actions")
        self.observation_space: spaces.Dict = observations
        self.action_space: spaces.Discrete = actions
        self.rng = random.Random()

    @property
    def tally(self) -> Tally:
        """Every opponent's finished episodes together."""
        return sum(self.tallies, Tally())

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        if self.fixedSeed is not None:
            seed = self.fixedSeed
        super().reset(seed=seed)
        if seed is not None:
            self.rng.seed(seed)
        self._start(seed)
        # The opponent's opening moves can end the episode before the learner's
        # first decision (Whitechapel's one night, police learning: Jack moves
        # first and may step home and declare at once). A gymnasium episode can't
        # be over at reset, so that game counts in the tally (the learner lost
        # it) and a new one starts.
        while self.env.terminations[self.side]:
            if self.fixedSeed is not None:
                raise RuntimeError(f"fixed game {self.fixedSeed} ends before the learner's first decision")
            self._record(self.env.infos[self.side][EPISODE_END])
            self._start(self.rng.randrange(2**31))
        return self._observation(), self._info()

    def _start(self, seed: int | None):
        self.moves.reset(seed=seed)
        self.opponent.startEpisode(self.rng)
        self._opponentPlays()

    def _record(self, end: EpisodeEnd) -> dict:
        """Count a finished episode; its info for the training library."""
        self.tallies[self.opponent.drawn].add(end)
        return self._info(won=end.winner == self.side)

    @staticmethod
    def _info(*, won: bool = False) -> dict:
        """A step's info: the same numeric keys on every step (training libraries
        stack infos, and Tianshou treats a missing key as a null value): won 0/1,
        whether the learner won the episode that just ended."""
        return {"won": float(won)}

    def step(self, action):
        self.moves.step(int(action))
        self._opponentPlays()
        reward = self.env.rewardSinceLastTurn(self.side)
        done = self.env.terminations[self.side]
        info = self._record(self.env.infos[self.side][EPISODE_END]) if done else self._info()
        return self._observation(), reward, done, False, info

    def _observation(self) -> dict:
        observation = self.env.observe(self.side)
        if not isinstance(observation, dict):
            raise TypeError(f"{self.game.name}'s observations are dicts, not {type(observation).__name__}")
        return observation

    def close(self):
        self.env.close()

    def _opponentPlays(self):
        while not self.env.terminations[self.side] and self.env.agent_selection != self.side:
            self.moves.step(self.opponent.act(self.env, self.rng))
