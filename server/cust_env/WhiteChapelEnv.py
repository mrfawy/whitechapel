import logging
from typing import Optional
import numpy as np
from gymnasium import spaces
import gymnasium.spaces.utils as su
from gymnasium.utils import EzPickle

from pettingzoo import AECEnv

from Game import Game, GameStatus
from cust_env.Potential import Potential
from cust_env.adapter.JackAdapter import JackAdapter
from cust_env.adapter.PoliceAdapter import PoliceAdapter
from events.GameEvent import ActorType
from fsm.GameEndState import GameEndState, GameStatusReason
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

        ob_sp, am = self.jackAdapter.getJackObservationSpace()
        am = self.jackAdapter.commandsToMask(
            self.game.fsm.currentState.getAvailableCommands()
        )

        return su.flatten(ob_sp, ob), am

    def observePolice(self):
        ob_sp, am = self.policeAdapter.getPoliceObservationSpace()

        ob = {
            "night": self.game.trackingFacade.getNight(),
            "move": self.game.trackingFacade.getMove(),
            "jackLocBelief": self.policeAdapter.belief2Vec(
                self.game.trackingFacade.jackTracker.jackLoc_belief
            ),
            "jackgoalBelief": self.policeAdapter.belief2Vec(
                self.game.trackingFacade.jackTracker.jackGoal_belief
            ),
            "activeSpot": self.game.trackingFacade.getActiveSpot().idx + 1
            if self.game.trackingFacade.getActiveSpot()
            else 0,
            "activeMember": self.policeAdapter.actorToIdx(
                self.game.trackingFacade.getActiveActor()
            ),
            "policeLoc": [
                l.idx for l in self.game.trackingFacade.getAllPoliceLocations()
            ],
        }

        ob_sp, am = self.policeAdapter.getPoliceObservationSpace()
        am = self.policeAdapter.commandsToMask(
            self.game.fsm.currentState.getAvailableCommands(),
        )

        return su.flatten(ob_sp, ob), am

    def stepPolice(self, action):
        print("police acting")
        adapter = PoliceAdapter(self.game.trackingFacade, self.game.graphFacade)
        cmd = adapter.actionToCmd(action)
        self.game.fsm.processCmd(cmd)

    def stepJack(self, action):
        print(f"jack acting:{action}")
        adapter = JackAdapter(self.game.trackingFacade, self.game.graphFacade)
        cmd = adapter.actionToCmd(action)
        self.game.fsm.processCmd(cmd)

    # reward from jack POV
    def calcRewards(
        self, p1: Potential, p2: Potential, end: Optional[GameEndState] = None
    ) -> float:
        if end:
            return 1 if end.jackWon else -1
        else:
            maxDist = 12  # check graphFacade.getMaxDist()
            r = [
                (p1.distToGoal - p2.distToGoal) / maxDist,
                (p2.distToAgents - p1.distToAgents) / maxDist,
                -0.5,  # penality for passing time
            ]
            return np.sum(r)

    def step(self, action):
        p1 = Potential(self.game.trackingFacade, self.game.graphFacade)
        if self.agent_selection == "police":
            self.stepPolice(action)
        else:
            self.stepJack(action)

        p2 = Potential(self.game.trackingFacade, self.game.graphFacade)

        r = (
            self.calcRewards(p1, p2)
            if self.game.getStatus() == GameStatus.IN_PROGRESS
            else self.calcRewards(p1, p2, self.game.fsm.currentState)
        )
        self.rewards["jack"] = r
        self.rewards["police"] = -1 * r

        self.agent_selection = self.getAgent()

        self.terminations = {
            i: self.game.getStatus() != GameStatus.IN_PROGRESS for i in self.agents
        }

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
        jack_obs, jack_am = self.jackAdapter.getJackObservationSpace()
        police_obs, police_am = self.policeAdapter.getPoliceObservationSpace()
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
                        "jack": jack_am,
                        "police": police_am,
                    }
                ),
            }
        )
        return out

    def action_space(self, agent):
        return spaces.Dict(
            {
                "jack": self.jackAdapter.getJackActionSpace(),
                "police": self.policeAdapter.getPoliceActionSpace(),
            }
        )

    def reset(self, seed=None, options=None):
        self.game = Game()
        self.agents = ["jack", "police"]
        self.possible_agents = self.agents  # agents don't leave
        self.rewards = {i: 0 for i in self.agents}
        self.terminations = {i: False for i in self.agents}
        self.truncations = {i: False for i in self.agents}
        self.infos = {i: {} for i in self.agents}
        self.agent_selection = self.getAgent()

        self.jackAdapter = JackAdapter(self.game.trackingFacade, self.game.graphFacade)
        self.policeAdapter = PoliceAdapter(
            self.game.trackingFacade, self.game.graphFacade
        )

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
