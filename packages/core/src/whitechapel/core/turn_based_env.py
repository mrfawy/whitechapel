import random
from abc import ABC, abstractmethod
from typing import Any, Generic, TypeVar

import numpy as np
from pettingzoo import AECEnv

from whitechapel.core.episode_end import EpisodeEnd
from whitechapel.core.observation_keys import (
    ACTION_MASK,
    EPISODE_END,
    EVENT_REWARD,
    OBSERVATION,
    OUTCOME_REWARD,
    SHAPING,
)
from whitechapel.core.reward_settings import RewardSettings
from whitechapel.core.side import Side

SideT = TypeVar("SideT", bound=Side)
SEEDS = 2**31  # a game's seed is below this


class TurnBasedEnv(AECEnv, Generic[SideT], ABC):
    """A two-sided, turn-based game as a PettingZoo (AEC) environment: what every
    game's environment shares, written once, so that a game says only its rules
    (the abstract methods).

    - Observations are {OBSERVATION: observation(side), ACTION_MASK: mask(side,
      legal)}, the legal actions only for the side to move.
    - Rewards: the outcome at the end (+-`outcome` of the reward settings), the
      game's rewards for events on the way (`eventRewards`: Whitechapel's nights),
      and potential-based shaping between a side's own decisions, F = phi(now)
      - phi(at its last decision) (Ng et al. 1999). Shaping only moves reward
      earlier, it never adds any: where a stretch of play ends (the game's end,
      or where the game says one does: `shapingRestarts`, Whitechapel's nights),
      each side's potential returns to its value at the side's first decision
      of the stretch, so every stretch's shaping adds up to exactly zero, and a
      game totals its outcome and its event rewards, whatever the potentials.
      Each part is also in the side's info (OUTCOME_REWARD, EVENT_REWARD,
      SHAPING: core/observation_keys.py).
    - Every game has a seed of its own (`gameSeed()`), so it can be played
      again from it: the reset's seed, or when a reset gives none, the next of
      the env's own stream of seeds, which the last seeded reset started. The
      game sets itself up from its seed alone (`newGame`).
    - At the end every side's info holds EPISODE_END, the game's EpisodeEnd,
      and the game's own extras.
    - An illegal action raises ValueError: `apply` refuses it."""

    metadata: dict[str, Any] = {"render_modes": [], "is_parallelizable": False}

    def __init__(self, sides: tuple[SideT, SideT], rewardSettings: RewardSettings):
        super().__init__()
        self.render_mode = None
        self.possible_agents: list[SideT] = list(sides)
        self.rewardSettings = rewardSettings
        self.lastPotential: dict[SideT, float] = {}  # each side's phi at its last decision
        self.stretchStart: dict[SideT, float] = {}  # each side's phi at its first decision of the stretch
        # each game's seed when a reset gives none: drawn from the stream the last seeded reset started
        self.seeds = random.Random()
        self._gameSeed: int | None = None

    # ---------- what a game says ----------

    @abstractmethod
    def newGame(self, seed: int) -> None:
        """Set up a new game from its seed alone: the same seed, the same game."""

    @abstractmethod
    def sideToMove(self) -> SideT:
        """The side whose turn it is."""

    @abstractmethod
    def legalActions(self) -> list[int]:
        """The legal actions of the side to move."""

    @abstractmethod
    def apply(self, action: int) -> None:
        """Play the side to move's action; ValueError when it is illegal."""

    @abstractmethod
    def ended(self) -> tuple[EpisodeEnd, dict[str, Any]] | None:
        """How the episode ended, with the game's own info for each side; None while it goes on."""

    @abstractmethod
    def observation(self, side: SideT) -> dict:
        """What `side` observes (its OBSERVATION part)."""

    @abstractmethod
    def mask(self, side: SideT, legal: list[int]) -> np.ndarray:
        """The side's ACTION_MASK: 1 for the actions in `legal`."""

    def potential(self, side: SideT) -> float:
        """The side's shaping potential phi now; no shaping by default."""
        return 0.0

    # ---------- the PettingZoo API, written once ----------

    def reset(self, seed: int | None = None, options: dict | None = None) -> None:
        if seed is not None:
            self.seeds.seed(seed)
        self._gameSeed = seed if seed is not None else self.seeds.randrange(SEEDS)
        self.newGame(self._gameSeed)
        self.agents = list(self.possible_agents)
        self.rewards = dict.fromkeys(self.agents, 0.0)
        self._cumulative_rewards = dict.fromkeys(self.agents, 0.0)
        self.terminations = dict.fromkeys(self.agents, False)
        self.truncations = dict.fromkeys(self.agents, False)
        self.infos = {side: {} for side in self.agents}
        self.lastPotential, self.stretchStart = {}, {}
        self.agent_selection = self.sideToMove()

    def observe(self, agent: SideT) -> dict:
        toMove = agent == self.agent_selection and not self.terminations[agent]
        return {
            OBSERVATION: self.observation(agent),
            ACTION_MASK: self.mask(agent, self.legalActions() if toMove else []),
        }

    def step(self, action: Any) -> None:
        side = self.agent_selection
        if self.terminations[side] or self.truncations[side]:
            self._was_dead_step(action)
            return
        self._cumulative_rewards[side] = 0.0
        potential = self.potential(side)
        self.apply(int(action))
        self.lastPotential[side] = potential
        self.stretchStart.setdefault(side, potential)
        self._clear_rewards()
        self.infos = {s: {} for s in self.agents}
        for s, reward in self.eventRewards().items():
            self.rewards[s] += reward
            self.infos[s][EVENT_REWARD] = reward
        if self.shapingRestarts():
            for s in self.agents:
                self._closeStretch(s)  # and count again from the side's next decision
        end = self.ended()
        if end is not None:
            self._finish(*end)
        else:
            nextSide = self.sideToMove()
            self._shape(nextSide, self.potential(nextSide))
            self.agent_selection = nextSide
        self._accumulate_rewards()

    def eventRewards(self) -> dict[SideT, float]:
        """What the last action earned each side beyond the outcome, for an event
        the game rewards on the way (Whitechapel: a night's end); asked once after
        every action. None by default."""
        return {}

    def shapingRestarts(self) -> bool:
        """Whether the last action ended a stretch of play whose shaping counts on
        its own (Whitechapel: a night): every side's potential returns there to
        its value at the side's first decision of the stretch, so the stretch's
        shaping adds up to zero, and no jump between stretches is paid. No by
        default: the whole game is one stretch."""
        return False

    def gameSeed(self) -> int:
        """The seed of the game in play: a reset with it plays the same game again."""
        if self._gameSeed is None:
            raise RuntimeError("no game yet: reset the env first")
        return self._gameSeed

    def rewardSinceLastTurn(self, side: SideT) -> float:
        """The side's reward since its last decision (outcome and shaping)."""
        return self._cumulative_rewards[side]

    def render(self) -> None:
        """Nothing to draw: a game is watched on its own board."""

    def close(self) -> None:
        """Nothing to release."""

    # ---------- helpers ----------

    def _finish(self, end: EpisodeEnd, extras: dict[str, Any]) -> None:
        for side in self.agents:
            outcome = self.rewardSettings.outcome * (1.0 if side == end.winner else -1.0)
            self.rewards[side] += outcome
            self.infos[side] |= {EPISODE_END: end, OUTCOME_REWARD: outcome, **extras}
            self._closeStretch(side)  # the game's end ends the last stretch
            self.terminations[side] = True

    def _closeStretch(self, side: SideT) -> None:
        """The side's potential back to its value at its first decision of the
        stretch, so the stretch's shaping adds up to zero; its next decision
        starts a new stretch."""
        if side in self.stretchStart:
            self._shape(side, self.stretchStart.pop(side))
        self.lastPotential.pop(side, None)

    def _shape(self, side: SideT, potentialNow: float) -> None:
        """Potential-based shaping between the side's consecutive decisions."""
        if side in self.lastPotential:
            shaping = potentialNow - self.lastPotential[side]
            self.rewards[side] += shaping
            self.infos[side][SHAPING] = shaping
