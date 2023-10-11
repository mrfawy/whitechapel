import logging
import numpy as np
from gymnasium import spaces
import gymnasium.spaces.utils as su
from gymnasium.utils import EzPickle

from pettingzoo import AECEnv

from Game import Game
from SpaceFactory import SpaceFactory
from commands.JackCommands import JackNoop, MoveJack
from events.GameEvent import ActorType
from ui.ui import UI
import Adapter as ad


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
            if self.game.activeActorTracker.activeActor.actorType == ActorType.jack
            else "police"
        )
        return out

    def observeJack(self):
        ob = {
            "night": self.game.nightTracker.currentNight,
            "move": self.game.moveTracker.currentMoveIdx,
            "jackLoc": self.game.jackTracker.jackLoc.idx,
            "jackGoal": self.game.jackTracker.jackGoal.idx,
            "policeLoc": [
                self.game.policeTracker.policeLoc[actor].idx
                for actor in [
                    ActorType.police_1,
                    ActorType.police_2,
                    ActorType.police_3,
                    ActorType.police_4,
                    ActorType.police_5,
                ]
            ],
        }

        ob_sp, am = self.sf.getJackObservationSpace()
        am = np.zeros_like(am.sample())

        for c in self.game.fsm.currentState.getAvailableCommands():
            if isinstance(c, JackNoop):
                am[0] = 1
            elif isinstance(c, MoveJack):
                am[c.to.id + 1] = 1

        print(self.game.fsm.currentState.currentState)

        return su.flatten(ob_sp, ob), am

    def observePolice(self):
        ob_sp, am = self.sf.getPoliceObservationSpace()

        ob = {
            "night": self.game.nightTracker.currentNight,
            "move": self.game.moveTracker.currentMoveIdx,
            "jackLocBelief": ad.processBelief(self.game.jackTracker.jackLoc_belief),
            "jackgoalBelief": ad.processBelief(self.game.jackTracker.jackGoal_belief),
            "activeSpot": 100,  # to search/arrest +1, if no spot selected
            "activeMember": ad.getActivePoliceIdx(self.game.activeActorTracker),
            "policeLoc": [
                self.game.policeTracker.policeLoc[actor].idx
                for actor in [
                    ActorType.police_1,
                    ActorType.police_2,
                    ActorType.police_3,
                    ActorType.police_4,
                    ActorType.police_5,
                ]
            ],
        }

        am = np.zeros_like(am.sample())
        for c in self.game.fsm.currentState.getAvailableCommands():
            pass

        print(self.game.fsm.currentState.currentState)
        return su.flatten(ob_sp, ob), am

    def stepPolice(self, action):
        print("police acting")
        self.rewards[self.agent_selection] = 0

    def stepJack(self, action):
        # noop
        if action == 0:  # noop
            print(f"jack:noop")
            pass
        else:
            moveTo = action - 1  # 1 for no op
            print(f"jack:moveTo{moveTo}")

        # fl = [0] * 197
        # fl[action] = 1
        # print(su.unflatten(self.sf.getJackActionSpace(), fl))
        self.rewards[self.agent_selection] = 0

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
