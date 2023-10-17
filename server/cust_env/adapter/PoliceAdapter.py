from typing import List
from commands.Command import Command, Noop
from commands.PoliceCommands import MovePolice, PoliceActor, PoliceArrest, PoliceSearch
from components.graph.GraphFacade import GraphFacade
from components.track.TrackingFacade import TrackingFacade
from cust_env.SpaceFactory import SpaceFactory
import numpy as np

from cust_env.adapter.EnvAdapter import EnvAdapter


class PoliceAdapter(EnvAdapter):
    def __init__(self, tf: TrackingFacade, gf: GraphFacade):
        super(PoliceAdapter, self).__init__(tf, gf)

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
        _, am = SpaceFactory().getPoliceObservationSpace()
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
