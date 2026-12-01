"""The checkpoint format of trained networks.

A checkpoint is one `.pt` file holding the actor and critic weights plus what's
needed to rebuild them:
    {"side": "jack", "net": "gnn", "hidden": 64, "layers": 2,
     "actor": ..., "critic": ..., "meta": {...}}
(`net` defaults to "mlp" and `layers` to 0 for checkpoints saved before the GNN.)
`meta` records the run (name, args, win rate) for later reference.

Training runs save to `training/checkpoints/<run>/` (`best.pt` = highest
evaluation win rate, `last.pt` = end of the run), next to the TensorBoard run
of the same name. To play a checkpoint, make it a policy:
`rl.policies.make(side, "path/to/best.pt")` (rl/policies/trained.py).
"""

from pathlib import Path
from typing import Any

import torch

from rl.env import WhitechapelEnv
from rl.networks import build
from rl.side import Side


def save(path: Path, side: Side, actor, critic, net: str, hidden: int, layers: int, meta: dict[str, Any]):
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "side": Side(side).value,
            "net": net,
            "hidden": hidden,
            "layers": layers,
            "actor": actor.state_dict(),
            "critic": critic.state_dict(),
            "meta": meta,
        },
        path,
    )


def loadActor(path: Path, env: WhitechapelEnv | None = None) -> tuple[Any, Side, dict[str, Any]]:
    """The actor of a checkpoint, ready to play (eval mode), its side, and its meta."""
    ck = torch.load(path, map_location="cpu")
    side = Side(ck["side"])
    env = env or WhitechapelEnv()
    actor, _ = build(
        ck.get("net", "mlp"),
        side,
        env.observation_space(side),
        env.action_space(side).n,
        ck["hidden"],
        ck.get("layers", 0),
    )
    actor.load_state_dict(ck["actor"])
    actor.eval()
    return actor, side, ck.get("meta", {})
