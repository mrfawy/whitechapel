"""Observations as node tables for the graph networks."""

import torch

from rl.networks.tensors import asTensor


def pool(h: torch.Tensor) -> torch.Tensor:
    """Mean and max over the nodes: one vector per sample."""
    return torch.cat([h.mean(dim=1), h.max(dim=1).values], dim=1)


def nodeInputs(obs, privileged: bool):
    """(spots, crossings, globals) tensors; with `privileged`, Jack's true location
    and hideout become two extra spot features (critic only)."""
    o = obs["observation"]
    spots, crossings, globals_ = asTensor(o["spots"]), asTensor(o["crossings"]), asTensor(o["globals"])
    if privileged and "privileged" in o:
        p = o["privileged"]
        spots = torch.cat([spots, asTensor(p["jack_location"])[..., None], asTensor(p["hideout"])[..., None]], dim=2)
    return spots, crossings, globals_


def nodeSizes(observationSpace, privileged: bool):
    """Feature counts per spot, per crossing, and global."""
    o = observationSpace["observation"]
    spot = o["spots"].shape[1] + (2 if privileged and "privileged" in o.spaces else 0)
    return spot, o["crossings"].shape[1], o["globals"].shape[0]
