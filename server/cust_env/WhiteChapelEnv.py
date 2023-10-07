import logging
import numpy as np
from gymnasium import spaces
from gymnasium.utils import EzPickle

from pettingzoo import AECEnv

from Game import Game
from SpacesFactory import SpacesFactory
from events.GameEvent import ActorType
from ui.ui import UI


class WhiteChapelEnv(AECEnv, EzPickle):
    metadata = {
        "render_modes": ["human"],
        "name": "whitechapel",
        "is_parallelizable": False,
        "render_fps": 60,
    }

    def __init__(self, render_mode: str | None = None):
        super().__init__()
        EzPickle.__init__(self, render_mode)
        self.game = Game()
        self.agents = [ActorType.jack, ActorType.police]
        self.possible_agents = self.agents  # agents don't leave
        sf = SpacesFactory()
        self.action_spaces = {
            ActorType.jack: sf.getJackActionSpace(),
            ActorType.police: sf.getPoliceActionSpace(),
        }
        self.observation_spaces = {
            ActorType.jack: sf.getJackObservationSpace(),
            ActorType.police: sf.getPoliceObservationSpace(),
        }
        self.rewards = {i: 0 for i in self.agents}
        self.terminations = {i: False for i in self.agents}
        self.truncations = {i: False for i in self.agents}
        self.infos = {i: {} for i in self.agents}
        self.agent_selection = self.getAgent()
        self.render_mode = render_mode
        self.screen = None

        if self.render_mode == "human":
            self.ui = UI(self.game)

    def getAgent(self):
        if self.game.activeActorTracker.activeActor == ActorType.jack:
            return ActorType.jack
        else:
            return ActorType.police

    def observeJack(self):
        obs = None
        mask = None
        return {"observation": obs, "action_mask": mask}

    def observePolice(self):
        obs = None
        mask = None
        return {"observation": obs, "action_mask": mask}

    def step(self, action):
        pass

    def observe(self, agent):
        if agent == ActorType.jack:
            return self.observeJack()
        else:
            return self.observePolice()

    def observation_space(self, agent):
        return self.observation_spaces[agent]

    def action_space(self, agent):
        return self.action_spaces[agent]

    def reset(self, seed=None, options=None):
        self.game.reset()

    def render(self):
        if self.render_mode is None:
            logging.warn(
                "You are calling render method without specifying any render mode."
            )
            return
        self.ui.render()

    def close(self):
        pass
