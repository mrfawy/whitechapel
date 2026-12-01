"""Letters from Whitechapel as a turn-based PettingZoo (AEC) environment.

Two agents, `Side.jack` and `Side.police`. Only the side whose turn it is acts; the police
agent acts for officers 1-5 one after another (R9). The rules come from the game
FSM (`Game`); this module only translates between the FSM and RL:
  - observations and action masks: `rl.encoding` (R2)
  - rewards: the outcome, plus shaping from `rl/potentials.py` and its shapers in `rl/shaping/`
    (R5), weighted by `rl/reward_config.py`; the outcome and shaping parts are in `infos[agent]`
  - illegal actions raise ValueError (fail loudly, never silently)
  - a game longer than MAX_STEPS raises RuntimeError: it can't happen under the
    rules, so it would be a bug (S3)

Options:
  singleNight:  end the episode when the first night ends (R6 stage 0). Jack
                escaping that night is a Jack win.
  rewardConfig: the reward weights and discounts (RewardConfig's defaults; without
                the belief, its `withoutBelief()`).
  render_mode:  "human" draws the board with the pygame UI (`server/ui/`) after
                every step; needs the `ui` dependency group.
  policeBelief: False switches the police belief tracker off, which makes the
                env ~12x faster. Only for runs where nobody reads the belief (Jack
                learning against belief-free bots): police observations then raise,
                and the shapers that read the belief must be off (the default here).
  shapers:      a list of `Shaper`s replacing the default ones from `rewardConfig`,
                to try other shaping functions.
"""

import random
from collections.abc import Sequence

from gymnasium import spaces
from pettingzoo import AECEnv

from commands.command import Command
from components.track.actor_type import ActorType
from fsm.game_end_state import GameEndState
from fsm.game_status import GameStatus
from fsm.game_status_reason import GameStatusReason
from game import Game
from rl.encoding import Encoding
from rl.game_facts import activeActor, currentState
from rl.outcome import Outcome
from rl.potentials import Potentials
from rl.reward_config import RewardConfig
from rl.shaping import Shaper
from rl.side import Side

MAX_STEPS = 3000  # a full game needs at most ~1,600 steps

OUTCOMES = {
    GameStatusReason.JackArrivedHideout: Outcome.JACK_ESCAPED,
    GameStatusReason.JackArrested: Outcome.JACK_ARRESTED,
    GameStatusReason.JackHasNoValidMoves: Outcome.JACK_OUT_OF_MOVES,
}


class WhitechapelEnv(AECEnv):
    metadata = {"name": "whitechapel_v0", "render_modes": ["human"], "is_parallelizable": False}

    def __init__(
        self,
        singleNight: bool = False,
        rewardConfig: RewardConfig | None = None,
        render_mode: str | None = None,
        policeBelief: bool = True,
        shapers: Sequence[Shaper] | None = None,
    ):
        super().__init__()
        if render_mode is not None and render_mode not in self.metadata["render_modes"]:
            raise ValueError(f"render_mode {render_mode!r}: None or one of {self.metadata['render_modes']}")
        self.render_mode = render_mode
        self.policeBelief = policeBelief
        if rewardConfig is None:
            rewardConfig = RewardConfig() if policeBelief else RewardConfig().withoutBelief()
        self.ui = None  # the pygame window, opened on the first render
        self.singleNight = singleNight
        self.rewardConfig = rewardConfig
        self.possible_agents = [Side.jack, Side.police]
        self._game: Game | None = None  # the game in play, from the first reset on
        probe = Game()  # only to size the spaces from the board
        self.encoding = Encoding(probe.graphFacade)
        self.potentials = (
            Potentials(shapers) if shapers is not None else Potentials.fromConfig(self.rewardConfig, probe.graphFacade)
        )
        if not policeBelief and self.potentials.readsBelief:
            raise ValueError("a reward shaper reads the police belief: set its weight to 0 or keep policeBelief=True")
        self._obsSpaces = {a: self.encoding.observationSpace(a) for a in self.possible_agents}
        self._actSpaces = {a: self.encoding.actionSpace(a) for a in self.possible_agents}

    def observation_space(self, agent: Side) -> spaces.Dict:
        return self._obsSpaces[agent]

    def action_space(self, agent: Side) -> spaces.Discrete:
        return self._actSpaces[agent]

    @property
    def game(self) -> Game:
        """The game in play."""
        if self._game is None:
            raise RuntimeError("no game yet: reset the env first")
        return self._game

    # ---------- AEC API ----------

    def reset(self, seed: int | None = None, options: dict | None = None):
        if seed is not None:
            random.seed(seed)  # the game FSM draws from Python's random
        self._game = Game(seed=seed, belief=self.policeBelief)
        self.agents = self.possible_agents[:]
        self.rewards = dict.fromkeys(self.agents, 0.0)
        self._cumulative_rewards = dict.fromkeys(self.agents, 0.0)
        self.terminations = dict.fromkeys(self.agents, False)
        self.truncations = dict.fromkeys(self.agents, False)
        self.infos = {a: {} for a in self.agents}
        self.steps = 0
        self.lastPhi: dict[str, float] = {}  # potential at each agent's last decision
        self.agent_selection = self._sideToMove()
        if self.render_mode == "human":
            self.render()

    def observe(self, agent: Side):
        obs = (
            self.encoding.jackObservation(self.game)
            if agent == Side.jack
            else self.encoding.policeObservation(self.game)
        )
        legal = self._legal() if agent == self.agent_selection and not self._over() else {}
        return {"observation": obs, "action_mask": self.encoding.mask(agent, legal)}

    def step(self, action):
        agent = self.agent_selection
        if self.terminations[agent] or self.truncations[agent]:
            self._was_dead_step(action)
            return
        self._cumulative_rewards[agent] = 0.0
        cmd = self._legal().get(int(action))
        if cmd is None:
            raise ValueError(f"illegal action {action} for {agent}")

        self.lastPhi[agent] = self.potentials(agent, self.game)
        self.game.fsm.processCmd(cmd, activeActor(self.game))
        self.steps += 1
        if self.steps > MAX_STEPS:
            raise RuntimeError(f"bug: game still running after {MAX_STEPS} steps")

        self._clear_rewards()
        self.infos = {a: {} for a in self.agents}
        if self._over():
            self._finish()
        else:
            nxt = self._sideToMove()
            self._shape(nxt, self.rewardConfig.gamma(nxt) * self.potentials(nxt, self.game))
            self.agent_selection = nxt
        self._accumulate_rewards()
        if self.render_mode == "human":
            self.render()

    def render(self):
        if self.render_mode is None:
            return
        if self.ui is None:
            from ui.ui import UI  # pygame only when rendering

            self.ui = UI(self.game)
        elif self.ui.game is not self.game:  # a reset makes a new Game
            self.ui.attach(self.game)
        if self.agents and all(self.terminations.values()):
            info = self.infos[self.agents[0]]
            self.ui.result = f"{info['outcome'].name.replace('_', ' ').lower()}: {info['winner'].value} wins"
        self.ui.render()

    def close(self):
        if self.ui is not None:
            import pygame

            pygame.quit()
            self.ui = None

    def legalActions(self):
        """Legal actions of the side to move, without building an observation."""
        return sorted(self._legal())

    # ---------- helpers ----------

    def _sideToMove(self) -> Side:
        return Side.jack if activeActor(self.game).actorType == ActorType.jack else Side.police

    def _legal(self) -> dict[int, Command]:
        cmds = currentState(self.game).getAvailableCommands(activeActor(self.game))
        return self.encoding.legalActions(self.agent_selection, cmds)

    def _over(self) -> bool:
        if self.game.getStatus() != GameStatus.IN_PROGRESS:
            return True
        return self.singleNight and self.game.trackingFacade.getNight() > 0

    def _shape(self, agent: Side, phiNow: float):
        """Potential-based shaping between this agent's consecutive decisions."""
        if agent in self.lastPhi:
            shaping = phiNow - self.lastPhi[agent]
            self.rewards[agent] += shaping
            self.infos[agent]["shaping"] = shaping

    def _finish(self):
        state = currentState(self.game)
        if self.game.getStatus() == GameStatus.IN_PROGRESS:  # single night: Jack got home
            outcome = Outcome.JACK_ESCAPED_NIGHT
        elif isinstance(state, GameEndState):
            outcome = OUTCOMES[state.reason]
        else:
            raise RuntimeError(f"bug: the game ended in {type(state).__name__}, not its end state")
        if outcome.jackWon != (self.game.getStatus() != GameStatus.JACK_LOST):
            raise RuntimeError(f"bug: outcome {outcome.name} contradicts {self.game.getStatus()}")
        winner = Side.jack if outcome.jackWon else Side.police
        for a in self.agents:
            win = a == winner
            self.rewards[a] = self.rewardConfig.outcome * (1.0 if win else -1.0)
            self.infos[a]["outcome_reward"] = self.rewards[a]
            self._shape(a, 0.0)  # potentials are 0 at the end
            self.infos[a]["outcome"] = outcome
            self.infos[a]["winner"] = winner
            self.terminations[a] = True
