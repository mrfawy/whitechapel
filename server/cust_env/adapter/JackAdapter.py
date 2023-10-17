from typing import List
from commands.Command import Command, Noop
from commands.JackCommands import MoveJackNormal
from components.graph.GraphFacade import GraphFacade
from components.track.TrackingFacade import TrackingFacade
from cust_env.SpaceFactory import SpaceFactory
import numpy as np

from cust_env.adapter.EnvAdapter import EnvAdapter


class JackAdapter(EnvAdapter):
    def __init__(self, tf: TrackingFacade, gf: GraphFacade):
        super(JackAdapter, self).__init__(tf, gf)

    def actionToCmd(self, action) -> Command:
        if action == 0:  # noop
            return Noop()
        else:
            to = self.jackLoc_idx_n[action - 1]  # 1 for noop
            return MoveJackNormal(to)

    def commandsToMask(self, cmds: List[Command]) -> np.ndarray:
        _, am = SpaceFactory().getJackObservationSpace()
        am = np.zeros_like(am.sample())

        for c in cmds:
            if isinstance(c, Noop):
                am[0] = 1
            elif isinstance(c, MoveJackNormal):
                am[c.to.idx + 1] = 1
        return am
