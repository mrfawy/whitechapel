"""Observations as node tables for the graph networks."""

import torch

from whitechapel.agents.networks.tensors import asTensor
from whitechapel.core.graph_spec import GraphSpec
from whitechapel.core.observation_keys import OBSERVATION, PRIVILEGED


def pool(h: torch.Tensor) -> torch.Tensor:
    """Mean and max over the nodes: one vector per sample."""
    return torch.cat([h.mean(dim=1), h.max(dim=1).values], dim=1)


def nodeInputs(
    obs, graph: GraphSpec, *, privileged: bool, device: torch.device | None = None
) -> tuple[list[torch.Tensor], torch.Tensor]:
    """(each node type's table, globals) as tensors on `device`; with
    `privileged`, the hidden truth (GraphSpec.privileged) becomes extra
    features of the first node type (critic only)."""
    o = obs[OBSERVATION]
    nodes = [asTensor(o[t.key], device) for t in graph.nodeTypes]
    globals_ = asTensor(o[graph.globalsKey], device)
    if privileged and PRIVILEGED in o:
        p = o[PRIVILEGED]
        # the spec's order (tensors.flatten sorts the keys instead); both orders
        # are baked into trained weights: keep each as it is
        nodes[0] = torch.cat([nodes[0]] + [asTensor(p[k], device)[..., None] for k in graph.privileged], dim=2)
    return nodes, globals_


def nodeSizes(observationSpace, graph: GraphSpec, *, privileged: bool) -> tuple[list[int], list[int], int]:
    """Per node type, its feature count and its node count; then the global feature count."""
    o = observationSpace[OBSERVATION]
    features = [o[t.key].shape[1] for t in graph.nodeTypes]
    if privileged and PRIVILEGED in o.spaces:
        features[0] += len(graph.privileged)
    counts = [o[t.key].shape[0] for t in graph.nodeTypes]
    return features, counts, o[graph.globalsKey].shape[0]
