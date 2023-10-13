from typing import Dict, List
from commands.Command import Command, Noop
from commands.JackCommands import MoveJackNormal
from commands.PoliceCommands import MovePolice, PoliceActor, PoliceArrest, PoliceSearch
from components.ActiveActorTracker import ActiveActorTracker
from components.graph.BoardLocation import BoardLocation
from components.graph.JackGraph import JackGraph
from components.graph.PoliceGraph import PoliceGraph
from cust_env.SpaceFactory import SpaceFactory
import numpy as np


def processBelief(bel: Dict[BoardLocation, float]) -> List[float]:
    out = [0] * len(bel.keys())
    for l, v in bel.items():
        out[l.idx] = v
    return out


def getActivePoliceIdx(activeActorTracker):
    if activeActorTracker.activeActor.actorType.startswith("police"):
        return int(activeActorTracker.activeActor.actorType.split("_")[1])  # police_*
    else:
        return 0  # no police is currently active


def actionToCmd_jack(action, jackGraph: JackGraph) -> Command:
    if action == 0:  # noop
        print(f"jack:noop")
        pass
    else:
        to = jackGraph.populateJackLoc(jackGraph.idx_id[action - 1])  # 1 for no op
        return MoveJackNormal(to)


def commandsToMask_jack(cmds: List[Command]) -> np.ndarray:
    _, am = SpaceFactory().getJackObservationSpace()
    am = np.zeros_like(am.sample())

    for c in cmds:
        if isinstance(c, Noop):
            am[0] = 1
        elif isinstance(c, MoveJackNormal):
            am[c.to.idx + 1] = 1
    return am


def commandsToMask_police(cmds: List[Command]) -> np.ndarray:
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


def actionToCmd_police(
    action, policeGraph: PoliceGraph, activeActorTracker: ActiveActorTracker
) -> Command:
    actor = PoliceActor(actorType=activeActorTracker.activeActor.actorType)
    if action == 0:  # noop
        print(f"police:noop")
    elif action == 1:
        return PoliceSearch(police=actor, at=None)  # todo fill with current active spot
    elif action == 2:
        return PoliceArrest(police=actor, at=None)
    else:
        to = policeGraph.populatePoliceLoc(
            policeGraph.idx_id[action - 3]
        )  # 3 for no op,search,arrest
        return MovePolice(police=actor, to=to)
