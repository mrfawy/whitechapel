from typing import Dict, List
from components.graph.JackGraph import BoardLocation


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
