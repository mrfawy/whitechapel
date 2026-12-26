"""Turning observations into tensors for the networks."""

import numpy as np
import torch

from thoth.core.graph_spec import GraphSpec
from thoth.core.observation_keys import CRITIC, OBSERVATION, PRIVILEGED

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


def criticObservation(obs):
    """What a critic reads, as one observation: every part of the actor's, and
    the critic's own (CRITIC, in training), without copying any
    (core/represented_side.py)."""
    if CRITIC not in obs:
        return obs
    actor, own = obs[OBSERVATION], obs[CRITIC]
    parts = dict(actor.items()) | dict(own.items())  # items, not iteration: a Batch iterates its rows
    return {OBSERVATION: parts}


def flatKeys(observationSpace, graph: GraphSpec | None) -> tuple[str, ...]:
    """The observation's parts the flat networks read, in their vector's order:
    with a graph, its node tables, then its globals (Whitechapel's spots,
    crossings, globals: trained weights have that order); without one, every
    part but the privileged one, in the space's order."""
    if graph is not None:
        return (*(t.key for t in graph.nodeTypes), graph.globalsKey)
    return tuple(k for k in observationSpace[OBSERVATION].spaces if k != PRIVILEGED)


def flatten(
    obs, keys: tuple[str, ...], *, privileged: bool = False, device: torch.device | None = None
) -> torch.Tensor:
    """The observation's parts `keys` (`flatKeys`) -> one vector per sample, on `device`."""
    o = obs[OBSERVATION]
    parts = [asTensor(o[k], device).flatten(1) for k in keys]
    if privileged and PRIVILEGED in o:
        p = o[PRIVILEGED]
        # sorted keys, gymnasium's Dict order; nodeInputs takes PRIVILEGED's order
        # instead. Both orders are baked into trained weights: keep each as it is.
        parts += [asTensor(p[k], device) for k in sorted(p.keys())]  # a Batch iterates its values
    return torch.cat(parts, dim=1)


def inputSize(observationSpace, keys: tuple[str, ...], *, privileged: bool = False) -> int:
    """The length of `flatten`'s vector for an observation space."""
    o = observationSpace[OBSERVATION]
    n = sum(int(np.prod(o[k].shape)) for k in keys)
    if privileged and PRIVILEGED in o.spaces:
        n += sum(int(np.prod(s.shape)) for s in o[PRIVILEGED].spaces.values())
    return n
