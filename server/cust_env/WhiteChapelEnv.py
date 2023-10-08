import logging
import numpy as np
from gymnasium import spaces
from gymnasium.utils import EzPickle

from pettingzoo import AECEnv

from Game import Game
from SpaceFactory import SpaceFactory
from events.GameEvent import ActorType
from ui.ui import UI


class WhiteChapelEnv(AECEnv, EzPickle):
    metadata = {
        "render_modes": ["human"],
        "name": "whitechapel",
        "is_parallelizable": False,
        "render_fps": 60,
    }

    def __init__(self, render_mode: str = None):
        super().__init__()
        EzPickle.__init__(self, render_mode)

        self.render_mode = render_mode
        self.reset()

        self.cnt = 0

    def getAgent(self):
        if self.game.activeActorTracker.activeActor == ActorType.jack:
            return "jack"
        else:
            return "police"

    def observeJack(self):
        ob, am = self.sf.getJackObservationSpace()
        return ob.sample(), am.sample()

    def observePolice(self):
        ob, am = self.sf.getPoliceObservationSpace()
        return ob.sample(), am.sample()

    def step(self, action):
        self.agent_selection = self.getAgent()
        self._cumulative_rewards[self.agent_selection] = 0
        self.rewards[self.agent_selection] = 0

        # todo replace with correct turns
        import random

        self.agent_selection = random.choice(self.agents)

        self.cnt += 1
        if self.cnt >= 20:
            self.rewards[self.agents[0]] += 1
            self.rewards[self.agents[1]] -= 1
            self.terminations = {i: True for i in self.agents}

        self._accumulate_rewards()
        if self.render_mode == "human":
            self.render()

    def observe(self, agent):
        jack_ob, jack_am = self.observeJack()
        police_ob, police_am = self.observePolice()
        out = {
            "observation": {"jack": jack_ob, "police": police_ob},
            "action_mask": {"jack": jack_am, "police": police_am},
        }
        return out

    def observation_space(self, agent):
        jack_obs, jack_am = self.sf.getJackObservationSpace()
        police_obs, police_am = self.sf.getPoliceObservationSpace()
        out = spaces.Dict(
            {
                "observation": spaces.Dict(
                    {
                        "jack": jack_obs,
                        "police": police_obs,
                    }
                ),
                "action_mask": spaces.Dict(
                    {
                        "jack": jack_am,  # todo fix 100 to correct size
                        "police": police_am,
                    }
                ),
            }
        )
        return out

    def action_space(self, agent):
        return spaces.Dict(
            {
                "jack": self.sf.getJackActionSpace(),
                "police": self.sf.getPoliceActionSpace(),
            }
        )

    def reset(self, seed=None, options=None):
        self.game = Game()
        self.agents = ["jack", "police"]
        self.possible_agents = self.agents  # agents don't leave
        self.sf = SpaceFactory()
        self.rewards = {i: 0 for i in self.agents}
        self.terminations = {i: False for i in self.agents}
        self.truncations = {i: False for i in self.agents}
        self.infos = {i: {} for i in self.agents}
        self.agent_selection = self.getAgent()

        if self.render_mode == "human":
            self.ui = UI(self.game)

        self._cumulative_rewards = {i: 0 for i in self.agents}

    def render(self):
        if self.render_mode is None:
            logging.warn(
                "You are calling render method without specifying any render mode."
            )
            return
        self.ui.render()

    def close(self):
        pass
