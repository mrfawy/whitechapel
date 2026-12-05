"""Observations as node tables for the graph networks."""

import torch

from agents.networks.tensors import asTensor
from rl.encoding import PRIVILEGED


def pool(h: torch.Tensor) -> torch.Tensor:
    """Mean and max over the nodes: one vector per sample."""
    return torch.cat([h.mean(dim=1), h.max(dim=1).values], dim=1)


def nodeInputs(obs, privileged: bool, device: torch.device | None = None):
    """(spots, crossings, globals) tensors on `device`; with `privileged`, the
    hidden truth (rl.encoding.PRIVILEGED: Jack's true spot, his hideout and the
    distances to them) becomes extra spot features (critic only)."""
    o = obs["observation"]
    spots, crossings, globals_ = (asTensor(o[k], device) for k in ("spots", "crossings", "globals"))
    if privileged and "privileged" in o:
        p = o["privileged"]
        # PRIVILEGED's order (tensors.flatten sorts the keys instead); both orders
        # are baked into trained weights: keep each as it is
        spots = torch.cat([spots] + [asTensor(p[k], device)[..., None] for k in PRIVILEGED], dim=2)
    return spots, crossings, globals_


def nodeSizes(observationSpace, privileged: bool):
    """Feature counts per spot, per crossing, and global."""
    o = observationSpace["observation"]
    spot = o["spots"].shape[1] + (len(PRIVILEGED) if privileged and "privileged" in o.spaces else 0)
    return spot, o["crossings"].shape[1], o["globals"].shape[0]
