from typing import List
from commands.Command import Command, Noop
from commands.JackCommands import MoveJackNormal
from components.graph.GraphFacade import GraphFacade
from components.track.TrackingFacade import TrackingFacade
import numpy as np

from cust_env.adapter.EnvAdapter import EnvAdapter

import gymnasium.spaces as spaces

import gymnasium.spaces.utils as su


class JackAdapter(EnvAdapter):
    def __init__(self, tf: TrackingFacade, gf: GraphFacade):
        super(JackAdapter, self).__init__(tf, gf)
        self.spotNum = len(self.jackLoc_idx_n)
        self.crossNum = len(self.policeLoc_idx_n)
        self.nightNum = 4
        self.moveNum = 20

    def getJackObservationSpace(self):
        maskLen = len(su.flatten_space(self.getJackActionSpace()).sample())
        action_mask = spaces.Box(0, 1, (maskLen,), dtype=np.int16)
        sp = spaces.Dict(
            {
                "observations": spaces.Dict(
                    {
                        "night": spaces.Discrete(self.nightNum),
                        "move": spaces.Discrete(self.moveNum),
                        "jackLoc": spaces.Discrete(self.spotNum),
                        "jackGoal": spaces.Discrete(self.spotNum),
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

    def getJackActionSpace(self):
        sp = spaces.Discrete(len(self.jackLoc_idx_n) + 1)  # noop or move
        return sp

    def actionToCmd(self, action) -> Command:
        if action == 0:  # noop
            return Noop()
        else:
            to = self.jackLoc_idx_n[action - 1]  # 1 for noop
            return MoveJackNormal(to)

    def commandsToMask(self, cmds: List[Command]) -> np.ndarray:
        ob = self.getJackObservationSpace()
        am = ob["action_mask"]
        am = np.zeros_like(am.sample())
        if not cmds:
            cmds = [Noop()]
        for c in cmds:
            if isinstance(c, Noop):
                am[0] = 1
            elif isinstance(c, MoveJackNormal):
                am[c.to.idx + 1] = 1
        return am
