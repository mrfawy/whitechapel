import logging
from typing import Any, Dict, List, Optional, Set, Tuple
import numpy as np
from gymnasium import spaces
import gymnasium.spaces.utils as su
from gymnasium.utils import EzPickle
from ray.rllib.env.env_context import EnvContext
from ray.rllib.utils.typing import AgentID


from Game import Game, GameStatus
from commands.PoliceCommands import PoliceActor
from components.track.ActiveActorTracker import Actor
from cust_env.Potential import Potential
from cust_env.adapter.JackAdapter import JackAdapter
from cust_env.adapter.PoliceAdapter import PoliceAdapter
from events.GameEvent import ActorType
from fsm.GameEndState import GameEndState, GameStatusReason
from ui.ui import UI

from ray.rllib.env.multi_agent_env import MultiAgentEnv

from ray.rllib.core.models.catalog import Catalog


class WhiteChapelEnv(MultiAgentEnv):
    def __init__(self, config: EnvContext):
        super().__init__()

        if config and "render_mode" in config:
            self.render_mode = config["render_mode"]
        else:
            self.render_mode = None

        self.reset()

        self.observation_space = self.getObservationSpace()
        self.action_space = self.getActionSpace()
        self._obs_space_in_preferred_format = True
        self._action_space_in_preferred_format = True

    def get_agent_ids(self) -> Set[AgentID]:
        return set(self.agents)

    def getAgent(self):
        out = (
            "jack"
            if self.game.trackingFacade.getActiveActor().actorType == ActorType.jack
            else "police"
        )
        return out

    def observeJack(self):
        am = self.jackAdapter.commandsToMask(
            self.game.fsm.currentState.getAvailableCommands(
                Actor(actorType=ActorType.jack)
            )
        )
        ob = {
            "observations": {
                "night": self.game.trackingFacade.getNight(),
                "move": self.game.trackingFacade.getMove(),
                "jackLoc": self.game.trackingFacade.getJackLoc().idx,
                "jackGoal": self.game.trackingFacade.jackTracker.jackGoal.idx,
                "police_1": self.game.trackingFacade.getPoliceLocation(
                    PoliceActor(actorType=ActorType.police_1)
                ).idx,
                "police_2": self.game.trackingFacade.getPoliceLocation(
                    PoliceActor(actorType=ActorType.police_2)
                ).idx,
                "police_3": self.game.trackingFacade.getPoliceLocation(
                    PoliceActor(actorType=ActorType.police_3)
                ).idx,
                "police_4": self.game.trackingFacade.getPoliceLocation(
                    PoliceActor(actorType=ActorType.police_4)
                ).idx,
                "police_5": self.game.trackingFacade.getPoliceLocation(
                    PoliceActor(actorType=ActorType.police_5)
                ).idx,
            },
            "action_mask": am,
        }

        return ob

    def observePolice(self):
        am = self.policeAdapter.commandsToMask(
            self.game.fsm.currentState.getAvailableCommands(
                self.game.trackingFacade.getActiveActor()
            ),
        )
        ob = {
            "observations": {
                "night": self.game.trackingFacade.getNight(),
                "move": self.game.trackingFacade.getMove(),
                "jackLocBelief": self.policeAdapter.belief2Vec(
                    self.game.trackingFacade.jackTracker.jackLoc_belief
                ),
                "jackGoalBelief": self.policeAdapter.belief2Vec(
                    self.game.trackingFacade.jackTracker.jackGoal_belief
                ),
                "activeSpot": self.game.trackingFacade.getActiveSpot().idx + 1
                if self.game.trackingFacade.getActiveSpot()
                else 0,
                "activeMember": self.policeAdapter.actorToIdx(
                    self.game.trackingFacade.getActiveActor()
                ),
                "police_1": self.game.trackingFacade.getPoliceLocation(
                    PoliceActor(actorType=ActorType.police_1)
                ).idx,
                "police_2": self.game.trackingFacade.getPoliceLocation(
                    PoliceActor(actorType=ActorType.police_2)
                ).idx,
                "police_3": self.game.trackingFacade.getPoliceLocation(
                    PoliceActor(actorType=ActorType.police_3)
                ).idx,
                "police_4": self.game.trackingFacade.getPoliceLocation(
                    PoliceActor(actorType=ActorType.police_4)
                ).idx,
                "police_5": self.game.trackingFacade.getPoliceLocation(
                    PoliceActor(actorType=ActorType.police_5)
                ).idx,
            },
            "action_mask": am,
        }

        return ob

    def stepPolice(self, action):
        adapter = PoliceAdapter(self.game.trackingFacade, self.game.graphFacade)
        cmd = adapter.actionToCmd(action)
        self.game.fsm.processCmd(cmd, self.game.trackingFacade.getActiveActor())

    def stepJack(self, action):
        adapter = JackAdapter(self.game.trackingFacade, self.game.graphFacade)
        cmd = adapter.actionToCmd(action)
        self.game.fsm.processCmd(cmd, self.game.trackingFacade.getActiveActor())

    def step(
        self, action_dict: Dict[str, Any]
    ) -> Tuple[
        Dict[Any, Any], Dict[Any, Any], Dict[Any, Any], Dict[Any, Any], Dict[Any, Any]
    ]:
        p1 = Potential(self.game.trackingFacade, self.game.graphFacade)
        # step all agents,typically just the active actor:
        for agent in action_dict:
            if agent == "jack":
                self.stepJack(action_dict[agent])
            else:
                self.stepPolice(action_dict[agent])

        p2 = Potential(self.game.trackingFacade, self.game.graphFacade)

        if self.render_mode == "human":
            self.render()

        rew = self.rewards(p1, p2)
        obs = self.obs()
        ter = self.terminations()
        trunc = self.truncations()
        infos = self.infos()
        out = (obs, rew, ter, trunc, infos)
        return out

    def getObservationSpace(self):
        jack_obs = self.jackAdapter.getJackObservationSpace()
        police_obs = self.policeAdapter.getPoliceObservationSpace()
        out = spaces.Dict(
            {
                "jack": jack_obs,
                "police": police_obs,
            }
        )
        return out

    def getActionSpace(self):
        return spaces.Dict(
            {
                "jack": self.jackAdapter.getJackActionSpace(),
                "police": self.policeAdapter.getPoliceActionSpace(),
            }
        )

    def obs(self) -> Dict[str, Any]:
        obs = {}
        done = self.game.getStatus() != GameStatus.IN_PROGRESS
        if not done:
            obs[self.getAgent()] = (
                self.observeJack()
                if self.getAgent() == "jack"
                else self.observePolice()
            )
        else:
            obs = {"jack": self.observeJack(), "police": self.observePolice()}

        return obs

    # reward from jack POV
    def rewards(self, p1: Potential, p2: Potential):
        r = 0
        if self.game.getStatus() == GameStatus.JACK_WON:
            r = 5
            self.done = True
        elif self.game.getStatus() == GameStatus.JACK_LOST:
            r = -5
            self.done = True
        # # jack made a move
        elif p1.distToGoal != p2.distToGoal:
            maxDist = 12  # check graphFacade.getMaxDist()
            rescale = 1
            r = np.sum(
                [
                    rescale * (-p2.distToGoal) / maxDist,
                    # (p2.distToAgents - p1.distToAgents) / maxDist,
                    # -0.2,  # penality for passing time
                ]
            )
        return {"jack": r, "police": 0}

    def terminations(self):
        done = self.game.getStatus() != GameStatus.IN_PROGRESS
        terminations = {i: done for i in self.agents}
        terminations["__all__"] = done
        return terminations

    def truncations(self):
        truncations = {i: False for i in self.agents}
        truncations["__all__"] = False  # required to terminate episode
        return truncations

    def infos(self):
        infos = {}
        done = self.game.getStatus() != GameStatus.IN_PROGRESS
        if not done:
            infos[self.getAgent()] = {}
        else:
            infos = {"jack": {}, "police": {}}
        return infos

    # New observations for each ready agent.

    def reset(
        self, *, seed=None, options=None
    ) -> Tuple[Dict[Any, Any], Dict[Any, Any]]:
        self.game = Game()
        self.agents: List[str] = ["jack", "police"]
        self.possible_agents = self.agents  # agents don't leave

        self.agent_selection = self.getAgent()

        self.jackAdapter = JackAdapter(self.game.trackingFacade, self.game.graphFacade)
        self.policeAdapter = PoliceAdapter(
            self.game.trackingFacade, self.game.graphFacade
        )

        if self.render_mode == "human":
            self.ui = UI(self.game)

        self.done = False
        return self.obs(), self.infos()

    def render(self):
        if self.render_mode is None:
            logging.warn(
                "You are calling render method without specifying any render mode."
            )
            return
        self.ui.render()

    def close(self):
        pass
