"""Trained policies: saving, loading, and playing them like a bot.

A checkpoint is one `.pt` file holding the actor and critic weights plus what's
needed to rebuild them:
    {"side": "jack", "net": "gnn", "hidden": 64, "layers": 0,
     "actor": ..., "critic": ..., "meta": {...}}
(`net` defaults to "mlp" and `layers` to 0 for checkpoints saved before the GNN.)
`meta` records the run (name, args, win rate) for later reference.

Training runs save to `training/checkpoints/<run>/` (`best.pt` = highest
evaluation win rate, `last.pt` = end of the run), next to the TensorBoard run
of the same name.
"""

import random
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np
import torch
from torch.distributions import Categorical

from rl.bots import Bot
from rl.common import Side
from rl.env import WhitechapelEnv
from rl.networks import build


def batch(obs):
    """Add a batch dimension to a (nested) observation."""
    if isinstance(obs, dict):
        return {k: batch(v) for k, v in obs.items()}
    return np.asarray(obs)[None]


def save(path: Path, side: Side, actor, critic, net: str, hidden: int, layers: int, meta: Dict[str, Any]):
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


def loadActor(path: Path, env: Optional[WhitechapelEnv] = None) -> Tuple[Any, Side, Dict[str, Any]]:
    """The actor of a checkpoint, ready to play (eval mode), its side, and its meta."""
    ck = torch.load(path, map_location="cpu")
    side = Side(ck["side"])
    env = env or WhitechapelEnv()
    actor, _ = build(ck.get("net", "mlp"), side, env.observation_space(side),
                     env.action_space(side).n, ck["hidden"], ck.get("layers", 0))
    actor.load_state_dict(ck["actor"])
    actor.eval()
    return actor, side, ck.get("meta", {})


def trainedPolicy(path: Path, greedy: bool = False, seed: int = 0) -> Bot:
    """A checkpoint as a bot: bot(env, agent, rng) -> action.

    greedy: always the most likely action; otherwise sample, as in training.
    Sampling uses its own generator (seeded with `seed`) and leaves `rng` alone, so
    the opponent's random choices stay the same as in a game without this policy.
    """
    actor, side, _ = loadActor(path)
    gen = torch.Generator().manual_seed(seed)

    def play(env: WhitechapelEnv, agent: Side, rng: random.Random) -> int:
        assert agent == side, f"{path} plays {side.value}, not {agent}"
        with torch.no_grad():
            logits, _ = actor(batch(env.observe(agent)))
        if greedy:
            return int(logits.argmax(dim=-1).item())
        return int(torch.multinomial(Categorical(logits=logits).probs, 1, generator=gen).item())

    return play
