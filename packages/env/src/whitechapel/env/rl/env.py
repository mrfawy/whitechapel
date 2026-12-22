"""Letters from Whitechapel as a turn-based PettingZoo (AEC) environment.

Two agents, `Side.jack` and `Side.police`. Only the side whose turn it is acts; the police
agent acts for officers 1-5 one after another (R9). The rules come from the game
FSM (`Engine`); this module only translates between the FSM and RL:
  - observations and action masks: `env/rl/encoding.py` (R2)
  - rewards: the outcome, plus shaping from `env/rl/potentials.py` and its shapers in `env/rl/shaping/`
    (R5), weighted by `env/rl/reward_config.py`; the outcome and shaping parts are in `infos[agent]`
  - illegal actions raise ValueError (fail loudly, never silently)
  - the PettingZoo bookkeeping, the outcome reward and the shaping between a
    side's own decisions are TurnBasedEnv's (core/turn_based_env.py)
  - a game longer than MAX_STEPS raises RuntimeError: it can't happen under the
    rules, so it would be a bug (S3)

Options:
  episode:      what one episode is (Episode): the whole game, or night 1 only (R6
                stage 0), where Jack escaping that night is a Jack win.
  rewardConfig: the reward weights and discounts (RewardConfig's defaults, for the
                belief tracked: `forBelief`).
  render_mode:  None only: the env draws nothing (gymnasium's API asks for the
                option). A game is watched on the board with `make play`.
  belief:       the police belief's settings; None tracks none, which makes the
                env ~12x faster. Only for runs where nobody reads the belief (Jack
                learning against belief-free bots): police observations then raise,
                and the shapers that read the belief must be off (the default here).
  shapers:      a list of `Shaper`s replacing the default ones from `rewardConfig`,
                to try other shaping functions.
"""

import random
from collections.abc import Sequence
from typing import Any

import numpy as np
from gymnasium import spaces

from whitechapel.core.episode_end import EpisodeEnd
from whitechapel.core.turn_based_env import TurnBasedEnv
from whitechapel.env.components.graph.graph_facade import GraphFacade
from whitechapel.env.components.track.belief.belief_settings import BeliefSettings
from whitechapel.env.engine import Engine
from whitechapel.env.rl.encoding import Encoding
from whitechapel.env.rl.episode import Episode
from whitechapel.env.rl.game_facts import activeActor
from whitechapel.env.rl.outcome import Outcome
from whitechapel.env.rl.potentials import Potentials
from whitechapel.env.rl.reward_config import RewardConfig
from whitechapel.env.rl.shaping import Shaper
from whitechapel.env.rl.side import Side
from whitechapel.env.rl.turn_view import TurnView

ARREST = "arrest"  # the game's own metric: the share of games that end in Jack's arrest
MAX_STEPS = 3000  # a full game needs at most ~1,600 steps


class WhitechapelEnv(TurnBasedEnv[Side]):
    metadata = {**TurnBasedEnv.metadata, "name": "whitechapel_v0"}

    def __init__(
        self,
        episode: Episode = Episode.game,
        rewardConfig: RewardConfig | None = None,
        render_mode: str | None = None,
        belief: BeliefSettings | None = BeliefSettings(),
        shapers: Sequence[Shaper] | None = None,
    ):
        if render_mode is not None:
            raise ValueError(f"render_mode {render_mode!r}: the env draws nothing (None); watch a game with make play")
        if rewardConfig is None:
            rewardConfig = RewardConfig().forBelief(belief)
        super().__init__((Side.jack, Side.police), rewardConfig)
        self.rewardConfig = rewardConfig
        self.belief = belief
        self.episode = episode
        self._view: TurnView | None = None  # the game in play and its reading, from the first reset on
        # each game's seed when a reset gives none: drawn from the stream the last seeded reset started
        self.seeds = random.Random()
        self.steps = 0
        board = GraphFacade()  # the spaces and the shapers come from the board, the same in every game
        self.encoding = Encoding(board)
        self.potentials = (
            Potentials(shapers) if shapers is not None else Potentials.fromConfig(self.rewardConfig, board)
        )
        if belief is None and self.potentials.readsBelief:
            raise ValueError("a reward shaper reads the police belief: set its weight to 0 or track the belief")
        self._obsSpaces = {a: self.encoding.observationSpace(a) for a in self.possible_agents}
        self._actSpaces = {a: self.encoding.actionSpace(a) for a in self.possible_agents}

    def observation_space(self, agent: Side) -> spaces.Dict:
        return self._obsSpaces[agent]

    def action_space(self, agent: Side) -> spaces.Discrete:
        return self._actSpaces[agent]

    @property
    def view(self) -> TurnView:
        """The game in play, as its players read it."""
        if self._view is None:
            raise RuntimeError("no game yet: reset the env first")
        return self._view

    @property
    def game(self) -> Engine:
        """The game in play."""
        return self.view.game

    # ---------- the rules (TurnBasedEnv): the game FSM's ----------

    def newGame(self, seed: int | None) -> None:
        if seed is not None:
            self.seeds.seed(seed)
        gameSeed = seed if seed is not None else self.seeds.randrange(2**31)
        self._view = TurnView(Engine(seed=gameSeed, belief=self.belief), self.encoding)
        self.steps = 0
        self.nightEnded = False  # whether the last action ended a night with Jack home

    def sideToMove(self) -> Side:
        return self.view.sideToMove()

    def legalActions(self) -> list[int]:
        """Legal actions of the side to move, without building an observation."""
        return self.view.legalActions()

    def apply(self, action: int) -> None:
        command = self.view.legalCommands().get(action)
        if command is None:
            raise ValueError(f"illegal action {action} for {self.agent_selection}")
        night = self.game.trackingFacade.night()
        self.game.fsm.processCmd(command, activeActor(self.game))
        self.nightEnded = self.game.trackingFacade.night() > night
        self.steps += 1
        if self.steps > MAX_STEPS:
            raise RuntimeError(f"bug: game still running after {MAX_STEPS} steps")

    def ended(self) -> tuple[EpisodeEnd, dict[str, Any]] | None:
        """How the game ended, with its `Outcome` in the info ("outcome"); a
        single night ends when Jack gets home (S4)."""
        if not self._over():
            return None
        outcome = Outcome.of(self.game.end())
        winner = Side.jack if outcome.jackWon else Side.police
        hits = frozenset({ARREST}) if outcome == Outcome.JACK_ARRESTED else frozenset()
        return EpisodeEnd(winner, hits), {"outcome": outcome}

    def observation(self, side: Side) -> dict:
        return self.view.observation(side)

    def mask(self, side: Side, legal: list[int]) -> np.ndarray:
        return self.encoding.mask(side, legal)

    def potential(self, side: Side) -> float:
        return self.potentials(side, self.game)

    def potentialParts(self, side: Side) -> dict[str, float]:
        """The side's potential by shaper, each named after its weight in the reward config."""
        return self.potentials.parts(side, self.game)

    def eventRewards(self) -> dict[Side, float]:
        """A night that ended with Jack home: +nightOutcome to Jack, - to the
        police. Not the night the episode ends on: that one is the outcome."""
        weight = self.rewardConfig.nightOutcome
        if not self.nightEnded or self._over() or weight == 0:
            return {}
        return {Side.jack: weight, Side.police: -weight}

    def shapingRestarts(self) -> bool:
        """At a night's end: a night's shaping counts on its own, and the next
        night's new positions pay nothing."""
        return self.nightEnded and not self._over()

    # ---------- helpers ----------

    def _over(self) -> bool:
        if self.game.end() is not None:
            return True
        return self.episode.singleNight and self.game.trackingFacade.night() > 0
