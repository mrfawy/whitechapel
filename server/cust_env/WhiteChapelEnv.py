import logging
import numpy as np
from gymnasium import spaces
import gymnasium.spaces.utils as su
from gymnasium.utils import EzPickle

from pettingzoo import AECEnv

from Game import Game
from SpaceFactory import SpaceFactory
from cust_env.Adapter import EnvAdapter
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
        out = (
            "jack"
            if self.game.trackingFacade.getActiveActor().actorType == ActorType.jack
            else "police"
        )
        return out

    def observeJack(self):
        ob = {
            "night": self.game.trackingFacade.getNight(),
            "move": self.game.trackingFacade.getMove(),
            "jackLoc": self.game.trackingFacade.getJackLoc().idx,
            "jackGoal": self.game.trackingFacade.jackTracker.jackGoal.idx,
            "policeLoc": [
                l.idx for l in self.game.trackingFacade.getAllPoliceLocations()
            ],
        }

        ob_sp, am = self.sf.getJackObservationSpace()
        am = ad.commandsToMask_jack(self.game.fsm.currentState.getAvailableCommands())

        return su.flatten(ob_sp, ob), am

    def observePolice(self):
        adapter = EnvAdapter(self.game.trackingFacade, self.game.graphFacade)
        ob_sp, am = self.sf.getPoliceObservationSpace()

        ob = {
            "night": self.game.trackingFacade.getNight(),
            "move": self.game.trackingFacade.getMove(),
            "jackLocBelief": adapter.belief2Vec(
                self.game.trackingFacade.jackTracker.jackLoc_belief
            ),
            "jackgoalBelief": adapter.belief2Vec(
                self.game.trackingFacade.jackTracker.jackGoal_belief
            ),
            "activeSpot": self.game.trackingFacade.getActiveSpot().idx + 1
            if self.game.trackingFacade.getActiveSpot()
            else 0,
            "activeMember": adapter.actorToIdx(
                self.game.trackingFacade.getActiveActor()
            ),
            "policeLoc": [
                l.idx for l in self.game.trackingFacade.getAllPoliceLocations()
            ],
        }

        ob_sp, am = self.sf.getPoliceObservationSpace()
        am = ad.commandsToMask_police(
            self.game.fsm.currentState.getAvailableCommands(),
        )

        return su.flatten(ob_sp, ob), am

    def stepPolice(self, action):
        print("police acting")
        cmd = ad.actionToCmd_police(
            action, self.game.trackingFacade, self.game.graphFacade
        )
        self.game.fsm.processCmd(cmd)

        self.rewards[self.agent_selection] = -0.1  # neg for passing time
        self.rewards[self.agent_selection] = 0

    def stepJack(self, action):
        print(f"jack acting:{action}")
        cmd = ad.actionToCmd_jack(action, self.game.graphFacade.gJack)
        self.game.fsm.processCmd(cmd)

        self.rewards[self.agent_selection] = -0.1  # neg for passing time

    def step(self, action):
        if self.agent_selection == "police":
            self.stepPolice(action)
        else:
            self.stepJack(action)

        self.agent_selection = self.getAgent()

        self.terminations = {i: False for i in self.agents}

        self._accumulate_rewards()

        if self.render_mode == "human":
            self.render()

    def observe(self, agent):
        jack_ob, jack_am = self.observeJack()
        police_ob, police_am = self.observePolice()
        out = {
            "observation": {
                "jack": jack_ob,
                "police": police_ob,
            },
            "action_mask": {"jack": jack_am, "police": police_am},
        }

        print(self.game.fsm.currentState)

        return out

    def observation_space(self, agent):
        jack_obs, jack_am = self.sf.getJackObservationSpace()
        police_obs, police_am = self.sf.getPoliceObservationSpace()
        out = spaces.Dict(
            {
                "observation": spaces.Dict(
                    {
                        "jack": su.flatten_space(jack_obs),
                        "police": su.flatten_space(police_obs),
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
