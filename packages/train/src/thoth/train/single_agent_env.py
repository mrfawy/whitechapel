"""One side learns, the other is a frozen opponent playing inside the env.

Turns a game's two-sided AEC env into a plain single-agent `gymnasium.Env` for
the learning side. The opponent (a mix of the run's opponents, one drawn per
game) plays its turns inside `step()`, so the learner only ever sees its own
turns, with the rewards that accumulated since its last action. In a
symmetric game the learner takes either seat, drawn per game
(core/seats.py), and the opponent the other.
"""

import random
from collections.abc import Sequence

import gymnasium
from gymnasium import spaces

from thoth.core.game import Game
from thoth.core.observation_keys import EPISODE_END
from thoth.core.observed import Observed
from thoth.core.represented_side import RepresentedSide
from thoth.core.seats import learnerSeat, seatsOf
from thoth.core.side import Side
from thoth.train.env_settings import EnvSettings
from thoth.train.policy_mix import PolicyMix


class SingleAgentEnv(gymnasium.Env):
    """The learner sees the game through its representations (the settings',
    core/represented_side.py): its observations are its actor's and its
    critic's, and its actions its own choices, each played as the game's action
    it names. The game's env runs what the learner's representation and the
    opponents read (`Policy.reads`), and no more.

    opponents: one mix for each seat the learner takes (`seatsOf`: its side,
    or both seats of a symmetric game), each playing the seat across from it.
    `seat` is the learner's seat in the game under way, `opponent` the mix it
    plays there.

    fixedSeed: replay the same game every episode (same setup, and the same
    opponent play for the same learner actions). A pipeline check: a working
    learner should master one fixed game quickly.

    It is the training's env: a run's evaluations play matches instead
    (train/evaluation_matches.py)."""

    def __init__(
        self,
        game: Game,
        side: Side,
        opponents: Sequence[PolicyMix],
        settings: EnvSettings,
    ):
        self.game, self.side, self.seat = game, side, side
        self.opponents = {seat: _across(seat, opponents) for seat in seatsOf(game, side)}
        if len(opponents) != len(self.opponents):
            raise ValueError(f"{len(opponents)} opponent mixes for {len(self.opponents)} seats: one mix a seat")
        self.fixedSeed = settings.fixedSeed
        self.represented = RepresentedSide(side, settings.representations)
        read = (mix.reads for mix in self.opponents.values())
        self.env = game.env(settings.episode, self.represented.reads.union(*read), settings.rewards)
        self.observation_space: spaces.Dict = self.represented.trainingSpace
        self.action_space: spaces.Discrete = spaces.Discrete(self.represented.actionCount)
        self.observed: Observed | None = None  # the learner's decision now: its observation and choices
        self.rng = random.Random()

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        if self.fixedSeed is not None:
            seed = self.fixedSeed
        super().reset(seed=seed)
        self._start(seed)
        # The opponent's opening moves can end the episode before the learner's
        # first decision (Whitechapel's one night, police learning: Jack moves
        # first and may step home and declare at once). A gymnasium episode can't
        # be over at reset, so that game is skipped (the learner had no part in
        # it) and a new one starts.
        while self.env.terminations[self.seat]:
            if self.fixedSeed is not None:
                raise RuntimeError(f"fixed game {self.fixedSeed} ends before the learner's first decision")
            self._start(None)  # the env's next game
        return self._observation(), self._info()

    @property
    def opponent(self) -> PolicyMix:
        """The mix the learner plays in the game under way."""
        return self.opponents[self.seat]

    def _start(self, seed: int | None):
        """A new game (`seed`'s, or the env's next), the learner's seat and its
        opponent drawn from the game's seed, so the game depends only on its
        seed and the learner's moves, never on the games before it."""
        self.env.reset(seed=seed)
        self.seat = learnerSeat(self.game, self.side, self.env.gameSeed())
        self.rng = random.Random(self.env.gameSeed())
        self.opponent.startEpisode(self.rng)
        self._opponentPlays()

    @staticmethod
    def _info(*, won: bool = False) -> dict:
        """A step's info: the same numeric keys on every step (training libraries
        stack infos, and Tianshou treats a missing key as a null value): won 0/1,
        whether the learner won the episode that just ended (a draw is no win)."""
        return {"won": float(won)}

    def step(self, action):
        if self.observed is None:
            raise RuntimeError("no game yet: reset the env first")
        self.env.step(self.observed.gameAction(int(action)))
        self._opponentPlays()
        reward = self.env.rewardSinceLastTurn(self.seat)
        done = self.env.terminations[self.seat]
        info = self._info(won=self.env.infos[self.seat][EPISODE_END].winner == self.seat) if done else self._info()
        return self._observation(), reward, done, False, info

    def _observation(self) -> dict:
        """The learner's observation now, its choices kept for its next step."""
        self.observed = self.represented.trainingObserved(self.env, self.seat)
        return self.observed.observation

    def close(self):
        self.env.close()

    def _opponentPlays(self):
        while not self.env.terminations[self.seat] and self.env.agent_selection != self.seat:
            self.env.step(self.opponent.act(self.env, self.rng))


def _across(seat: Side, opponents: Sequence[PolicyMix]) -> PolicyMix:
    """The mix that plays across from the learner's `seat`; ValueError when there is not exactly one."""
    playing = [mix for mix in opponents if mix.side == seat.opponent]
    if len(playing) != 1:
        raise ValueError(
            f"the opponents {list(opponents)}: one mix doesn't play {seat.opponent.value}, across the learner's seat"
        )
    return playing[0]
