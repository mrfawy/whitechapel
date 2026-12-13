"""The policy and value networks (doc/rl-review.md B6, R3): plain PyTorch modules,
observation in, logits or value out. The action mask is applied inside the actor,
so no library has to support masking. The police critic also reads the
`privileged` hidden truth (R5); the actor never does.

Inputs may be numpy arrays, torch tensors or a Tianshou `Batch` with the same
nested keys; the first dimension is the batch.

    tensors.py        input helpers (asTensor, batch, flatKeys, flatten, inputSize, MASKED)
    mlp.py            the feed-forward layer stack
    masked_actor.py   MaskedActor: the flat MLP actor
    critic.py         Critic: the flat MLP critic
    gnn/              the graph networks (R3)
    network_family.py NetworkFamily: a kind of network (its shape, how a checkpoint keeps it, what it builds)
    network_registry.py  the kinds by name (registerNetwork, networkFamily, networkKinds)
    flat_shape.py     FlatShape: the flat network's width
    flat_family.py    FlatFamily: the flat networks, registered as mlp
    network_spec.py   NetworkSpec: the actor's kind and shape and the critic's, and build()
"""

from whitechapel.agents.networks import gnn  # registers the graph kinds, gnn and gat
from whitechapel.agents.networks.critic import Critic
from whitechapel.agents.networks.flat_family import FlatFamily
from whitechapel.agents.networks.flat_shape import FlatShape
from whitechapel.agents.networks.masked_actor import MaskedActor
from whitechapel.agents.networks.network_registry import networkFamily, networkKinds, registerNetwork
from whitechapel.agents.networks.network_spec import DEFAULT_KIND, NetworkSpec
from whitechapel.agents.networks.tensors import MASKED, asTensor, batch, flatKeys, flatten, inputSize

__all__ = [
    "Critic",
    "DEFAULT_KIND",
    "FlatFamily",
    "FlatShape",
    "MaskedActor",
    "MASKED",
    "NetworkSpec",
    "gnn",
    "networkFamily",
    "networkKinds",
    "registerNetwork",
    "asTensor",
    "batch",
    "flatKeys",
    "flatten",
    "inputSize",
]
