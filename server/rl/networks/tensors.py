"""Turning observations into tensors for the networks."""

import numpy as np
import torch

MASKED = -1e9  # logit for illegal actions: probability ~0, no NaN in the entropy


def asTensor(x, device: torch.device | None = None) -> torch.Tensor:
    """A float tensor from a numpy array, a tensor or a list, on `device` (the CPU by default)."""
    return torch.as_tensor(np.asarray(x) if not torch.is_tensor(x) else x, dtype=torch.float32, device=device)


def deviceOf(module: torch.nn.Module) -> torch.device:
    """Where a network's weights are: its inputs are made there."""
    return next(module.parameters()).device


def batch(obs):
    """Add a batch dimension to a (nested) observation, e.g. one env.observe() result."""
    if isinstance(obs, dict):
        return {k: batch(v) for k, v in obs.items()}
    return np.asarray(obs)[None]


def flatten(obs, privileged: bool = False, device: torch.device | None = None) -> torch.Tensor:
    """Per-node tables and globals -> one vector per sample, on `device`."""
    o = obs["observation"]
    parts = [asTensor(o[k], device).flatten(1) for k in ("spots", "crossings")] + [asTensor(o["globals"], device)]
    if privileged and "privileged" in o:
        p = o["privileged"]
        # sorted keys, gymnasium's Dict order; nodeInputs takes PRIVILEGED's order
        # instead. Both orders are baked into trained weights: keep each as it is.
        parts += [asTensor(p[k], device) for k in sorted(p)]
    return torch.cat(parts, dim=1)


def inputSize(observationSpace, privileged: bool = False) -> int:
    """The length of `flatten`'s vector for an observation space."""
    o = observationSpace["observation"]
    n = int(np.prod(o["spots"].shape) + np.prod(o["crossings"].shape) + o["globals"].shape[0])
    if privileged and "privileged" in o.spaces:
        n += sum(int(np.prod(s.shape)) for s in o["privileged"].spaces.values())
    return n
