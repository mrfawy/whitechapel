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
    network_kind.py   NetworkKind: mlp, gnn or gat
    network_spec.py   NetworkSpec: the actor's kind and shape and the critic's (the defaults), and build()
"""

from whitechapel.agents.networks.critic import Critic
from whitechapel.agents.networks.masked_actor import MaskedActor
from whitechapel.agents.networks.network_kind import NetworkKind
from whitechapel.agents.networks.network_spec import NetworkSpec
from whitechapel.agents.networks.tensors import MASKED, asTensor, batch, flatKeys, flatten, inputSize

__all__ = [
    "Critic",
    "MaskedActor",
    "MASKED",
    "NetworkKind",
    "NetworkSpec",
    "asTensor",
    "batch",
    "flatKeys",
    "flatten",
    "inputSize",
]
