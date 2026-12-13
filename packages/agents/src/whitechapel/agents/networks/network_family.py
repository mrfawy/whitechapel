from typing import Any, ClassVar, Protocol

from gymnasium import spaces
from torch import nn

from whitechapel.core.graph_spec import GraphSpec


class NetworkFamily(Protocol):
    """A kind of network (a flat MLP, a graph network, ...), registered under its
    name (agents/networks/network_registry.py): the shape it takes, how a
    checkpoint keeps that shape, and the actor and critic it builds. NetworkSpec
    names a kind and holds its shape, and asks the kind for everything else, so a
    new kind is one registered class with its shape and modules.

    `shape` is a frozen dataclass whose fields made with `option` are the kind's
    settings (--actor-hidden, a config's [jack.actor] hidden); its defaults are
    the kind's."""

    shape: ClassVar[type]

    def shapeName(self, shape: Any) -> str:
        """The shape in a network's name, after its kind: "256" for mlp256, "2x64h128" for gnn2x64h128."""
        ...

    def shapeLabel(self, shape: Any) -> str:
        """The shape in a run's name, after its kind: "" for mlp, "2h128" for gnn2h128."""
        ...

    def record(self, shape: Any) -> dict[str, Any]:
        """The shape as a checkpoint keeps it (agents/checkpoint.py), next to its "net"."""
        ...

    def shapeFrom(self, record: dict[str, Any]) -> Any:
        """The shape a checkpoint kept (`record`'s keys, read back)."""
        ...

    def actor(self, shape: Any, observationSpace: spaces.Dict, actions: int, graph: GraphSpec | None) -> nn.Module:
        """A new actor of this shape: observations in, masked action logits out."""
        ...

    def critic(self, shape: Any, observationSpace: spaces.Dict, graph: GraphSpec | None) -> nn.Module:
        """A new critic of this shape: observations in, a value out."""
        ...
