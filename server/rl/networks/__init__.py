"""The policy and value networks (doc/rl-review.md B6, R3): plain PyTorch modules,
observation in, logits or value out. The action mask is applied inside the actor,
so no library has to support masking. The police critic also reads the
`privileged` hidden truth (R5); the actor never does.

Inputs may be numpy arrays, torch tensors or a Tianshou `Batch` with the same
nested keys; the first dimension is the batch.

    tensors.py        input helpers (asTensor, batch, flatten, inputSize, MASKED)
    mlp.py            the feed-forward layer stack
    masked_actor.py   MaskedActor: the flat MLP actor
    critic.py         Critic: the flat MLP critic
    gnn/              the graph networks (R3)
    build.py          build(net, ...): the actor and critic of a kind
    network_spec.py   NetworkSpec: which network a new player gets (kind and shape)
"""

from rl.networks.build import NETS, build
from rl.networks.critic import Critic
from rl.networks.masked_actor import MaskedActor
from rl.networks.network_spec import NetworkSpec
from rl.networks.tensors import MASKED, asTensor, batch, flatten, inputSize

__all__ = [
    "NETS",
    "build",
    "Critic",
    "MaskedActor",
    "MASKED",
    "NetworkSpec",
    "asTensor",
    "batch",
    "flatten",
    "inputSize",
]
