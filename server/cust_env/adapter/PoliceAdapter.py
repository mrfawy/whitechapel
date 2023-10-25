from typing import List
from commands.Command import Command, Noop
from commands.PoliceCommands import MovePolice, PoliceActor, PoliceArrest, PoliceSearch
from components.graph.GraphFacade import GraphFacade
from components.track.TrackingFacade import TrackingFacade
import numpy as np

from cust_env.adapter.EnvAdapter import EnvAdapter


import gymnasium.spaces as spaces

import gymnasium.spaces.utils as su


class PoliceAdapter(EnvAdapter):
    def __init__(self, tf: TrackingFacade, gf: GraphFacade):
        super(PoliceAdapter, self).__init__(tf, gf)
        self.spotNum = len(self.jackLoc_idx_n)
        self.crossNum = len(self.policeLoc_idx_n)
        self.nightNum = 4
        self.moveNum = 20
        self.activeMemberNum = 5 + 1  # +1 for no active
        self.activeSpotNum = self.spotNum + 1  # +1 for no active

    def getPoliceObservationSpace(self):
        maskLen = len(su.flatten_space(self.getPoliceActionSpace()).sample())
        action_mask = spaces.Box(0, 1, (maskLen,), dtype=np.int16)
        sp = spaces.Dict(
            {
                "observations": spaces.Dict(
                    {
                        "night": spaces.Discrete(self.nightNum),
                        "move": spaces.Discrete(self.moveNum),
                        "jackLocBelief": spaces.Box(
                            0, 1, (self.spotNum,), dtype=np.float32
                        ),
                        "jackGoalBelief": spaces.Box(
                            0, 1, (self.spotNum,), dtype=np.float32
                        ),
                        "activeSpot": spaces.Discrete(
                            self.activeSpotNum
                        ),  # to search/arrest +1, if no spot selected
                        "activeMember": spaces.Discrete(
                            self.activeMemberNum
                        ),  # no active
                        "police_1": spaces.Discrete(self.crossNum),
                        "police_2": spaces.Discrete(self.crossNum),
                        "police_3": spaces.Discrete(self.crossNum),
                        "police_4": spaces.Discrete(self.crossNum),
                        "police_5": spaces.Discrete(self.crossNum),
                    }
                ),
                "action_mask": action_mask,
            }
        )

        return sp

    def getPoliceActionSpace(self):
        sp = spaces.Discrete(self.crossNum + 3)  # noop,seach,arrest, or move
        return sp

    def actionToCmd(self, action) -> Command:
        actor = PoliceActor(actorType=self.trackingFacade.getActiveActor().actorType)
        if action == 0:  # noop
            return Noop()
        elif action == 1:
            return PoliceSearch(police=actor, at=self.trackingFacade.getActiveSpot())
        elif action == 2:
            return PoliceArrest(police=actor, at=self.trackingFacade.getActiveSpot())
        else:  # move
            to = self.policeLoc_idx_n[action - 3]  # 3 for no op,search,arrest
            return MovePolice(police=actor, to=to)

    def commandsToMask(self, cmds: List[Command]) -> np.ndarray:
        ob = self.getPoliceObservationSpace()
        am = ob["action_mask"]
        am = np.zeros_like(am.sample())
        # noop,seach,arrest, or move
        for c in cmds:
            if isinstance(c, Noop):
                am[0] = 1
            elif isinstance(c, PoliceSearch):
                am[1] = 1
            elif isinstance(c, PoliceArrest):
                am[2] = 1
            elif isinstance(c, MovePolice):
                am[3 + c.to.idx] = 1
        return am
