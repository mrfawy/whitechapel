"""Plain feed-forward networks for the first training stages (doc/rl-review.md B6).

Plain PyTorch modules (R1, B6): observation in, logits or value out. The action
mask is applied inside the actor, so no library has to support masking. The
police critic also reads the `privileged` hidden truth (R5); the actor never does.

Inputs may be numpy arrays, torch tensors or a Tianshou `Batch` with the same
nested keys; the first dimension is the batch.
"""

from typing import Any, Optional

import numpy as np
import torch
from torch import nn

MASKED = -1e9  # logit for illegal actions: probability ~0, no NaN in the entropy


def _t(x) -> torch.Tensor:
    return torch.as_tensor(np.asarray(x) if not torch.is_tensor(x) else x, dtype=torch.float32)


def batch(obs):
    """Add a batch dimension to a (nested) observation, e.g. one env.observe() result."""
    if isinstance(obs, dict):
        return {k: batch(v) for k, v in obs.items()}
    return np.asarray(obs)[None]


def flatten(obs, privileged: bool = False) -> torch.Tensor:
    """Per-node tables and globals -> one vector per sample."""
    o = obs["observation"]
    parts = [_t(o["spots"]).flatten(1), _t(o["crossings"]).flatten(1), _t(o["globals"])]
    if privileged and "privileged" in o:
        p = o["privileged"]
        parts += [_t(p["jack_location"]), _t(p["hideout"])]
    return torch.cat(parts, dim=1)


def inputSize(observationSpace, privileged: bool = False) -> int:
    o = observationSpace["observation"]
    n = int(np.prod(o["spots"].shape) + np.prod(o["crossings"].shape) + o["globals"].shape[0])
    if privileged and "privileged" in o.spaces:
        n += sum(int(np.prod(s.shape)) for s in o["privileged"].spaces.values())
    return n


def mlp(inputs: int, outputs: int, hidden: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Linear(inputs, hidden), nn.ReLU(),
        nn.Linear(hidden, hidden), nn.ReLU(),
        nn.Linear(hidden, outputs),
    )


class MaskedActor(nn.Module):
    """obs -> masked logits. Never reads the privileged part."""

    def __init__(self, observationSpace, actions: int, hidden: int = 256):
        super().__init__()
        self.net = mlp(inputSize(observationSpace), actions, hidden)

    def forward(self, obs, state: Optional[Any] = None, info: Optional[Any] = None):
        logits = self.net(flatten(obs, privileged=False))
        mask = _t(obs["action_mask"]) > 0
        return logits.masked_fill(~mask, MASKED), state


class Critic(nn.Module):
    """obs -> value. Uses the privileged hidden truth when the side has it (police)."""

    def __init__(self, observationSpace, hidden: int = 256):
        super().__init__()
        self.net = mlp(inputSize(observationSpace, privileged=True), 1, hidden)

    def forward(self, obs, **kwargs):
        return self.net(flatten(obs, privileged=True))


NETS = ("mlp", "gnn")


def build(net: str, side, observationSpace, actions: int, hidden: int, layers: int = 0):
    """(actor, critic) of the given kind: "mlp" (flat, B6) or "gnn" (rl/gnn.py, R3)."""
    if net == "mlp":
        return MaskedActor(observationSpace, actions, hidden), Critic(observationSpace, hidden)
    if net == "gnn":
        from rl.gnn import GraphActor, GraphCritic

        return (
            GraphActor(observationSpace, side, hidden, layers),
            GraphCritic(observationSpace, hidden, layers),
        )
    raise ValueError(f"unknown network {net!r}; choose from {NETS}")
