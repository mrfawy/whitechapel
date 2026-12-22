"""One population learns, a frozen opponent plays the other seat inside the env (doc/rl-review.md R6.3).

Turns a game's two-sided AEC env into a plain single-agent `gymnasium.Env` for
the learner. The opponent's turns happen inside `step()`, so the learner only
ever sees its own turns, with the rewards that accumulated since its last
action. A population of an asymmetric game always plays its one seat; one of a
symmetric game alternates seats from episode to episode, so it learns both.
"""

import random

import gymnasium
from gymnasium import spaces

from whitechapel.core.episode_end import EpisodeEnd
from whitechapel.core.game import Game
from whitechapel.core.observation_keys import EPISODE_END
from whitechapel.core.policy import Policy
from whitechapel.core.population import Population
from whitechapel.core.side import Side
from whitechapel.train.env_settings import EnvSettings
from whitechapel.train.learner_tally import LearnerTally
from whitechapel.train.opponents import Opponents


class SingleAgentEnv(gymnasium.Env):
    """The game's env runs what the learner's observation and the opponents read
    (`Game.observationReads`, `Opponents.reads`), and no more.

    fixedSeed: replay the same game every episode (same setup, and the same
    opponent play for the same learner actions). A pipeline check: a working
    learner should master one fixed game quickly (doc/rl-review.md R6.1).

    `tally` counts the finished episodes since it was last replaced, from the
    learner's point of view; evaluation replaces and reads it in the worker processes."""

    def __init__(self, game: Game, population: Population, opponents: Opponents, settings: EnvSettings):
        self.game, self.population, self.opponents = game, population, opponents
        self.fixedSeed = settings.fixedSeed
        self.tally = LearnerTally()
        reads = frozenset().union(*(game.observationReads(seat) for seat in population.seats)) | opponents.reads
        self.env = game.env(settings.episode, reads, settings.rewards)
        observations, actions = _spaces(self.env, population)
        if not isinstance(observations, spaces.Dict) or not isinstance(actions, spaces.Discrete):
            raise ValueError(f"{game.name}'s learners need dict observations and discrete actions")
        self.observation_space: spaces.Dict = observations
        self.action_space: spaces.Discrete = actions
        self.rng = random.Random()
        self.episodes = 0
        self.seat: Side = population.seats[0]
        self.opponent: Policy | None = None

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
        while self.env.terminations[self.seat]:
            if self.fixedSeed is not None:
                raise RuntimeError(f"fixed game {self.fixedSeed} ends before the learner's first decision")
            self._record(self.env.infos[self.seat][EPISODE_END])
            self._start(self.rng.randrange(2**31))
        return self._observation(), self._info()

    def _start(self, seed: int | None):
        seats = self.population.seats
        self.seat = seats[self.episodes % len(seats)]
        self.episodes += 1
        self.env.reset(seed=seed)
        self.opponent = self.opponents.next(self.seat.opponent, self.rng)
        self.opponent.startEpisode(self.rng)
        self._opponentPlays()

    def _record(self, end: EpisodeEnd) -> dict:
        """Count a finished episode; its info for the training library."""
        self.tally.add(end, self.seat)
        return self._info(won=_points(end, self.seat))

    @staticmethod
    def _info(*, won: float = 0.0) -> dict:
        """A step's info: the same numeric keys on every step (training libraries
        stack infos, and Tianshou treats a missing key as a null value): won 0,
        0.5 or 1, the learner's share of the episode that just ended (a draw: half)."""
        return {"won": won}

    def step(self, action):
        self.env.step(int(action))
        self._opponentPlays()
        reward = self.env.rewardSinceLastTurn(self.seat)
        done = self.env.terminations[self.seat]
        info = self._record(self.env.infos[self.seat][EPISODE_END]) if done else self._info()
        return self._observation(), reward, done, False, info

    def _observation(self) -> dict:
        observation = self.env.observe(self.seat)
        if not isinstance(observation, dict):
            raise TypeError(f"{self.game.name}'s observations are dicts, not {type(observation).__name__}")
        return observation

    def close(self):
        self.env.close()

    def _opponentPlays(self):
        if self.opponent is None:
            raise RuntimeError("no opponent before the episode starts")
        while not self.env.terminations[self.seat] and self.env.agent_selection != self.seat:
            self.env.step(self.opponent.act(self.env, self.rng))


def _spaces(env, population: Population) -> tuple[spaces.Space, spaces.Space]:
    """The population's observation and action spaces: its seats', which must be the same."""
    first = population.seats[0]
    observations, actions = env.observation_space(first), env.action_space(first)
    for seat in population.seats[1:]:
        if env.observation_space(seat) != observations or env.action_space(seat) != actions:
            raise ValueError(f"{population.name}'s seats must share their observation and action spaces")
    return observations, actions


def _points(end: EpisodeEnd, seat: Side) -> float:
    """1 for a win, 0.5 for a draw, 0 for a loss."""
    if end.winner is None:
        return 0.5
    return 1.0 if end.winner == seat else 0.0
