from typing import Any, ClassVar

from gymnasium import spaces
from torch import nn

from whitechapel.agents.networks.critic import Critic
from whitechapel.agents.networks.flat_shape import FlatShape
from whitechapel.agents.networks.masked_actor import MaskedActor
from whitechapel.agents.networks.network_registry import registerNetwork
from whitechapel.agents.networks.tensors import flatKeys
from whitechapel.core.graph_spec import GraphSpec


@registerNetwork("mlp")
class FlatFamily:
    """The flat networks (doc/rl-review.md B6): MaskedActor and Critic. They read
    the observation's parts in the game's graph order when it has one."""

    shape: ClassVar[type] = FlatShape

    def shapeName(self, shape: FlatShape) -> str:
        return str(shape.hidden)

    def shapeLabel(self, shape: FlatShape) -> str:
        return ""

    def record(self, shape: FlatShape) -> dict[str, Any]:
        return {"hidden": shape.hidden}

    def shapeFrom(self, record: dict[str, Any]) -> FlatShape:
        return FlatShape(record["hidden"])  # older checkpoints also kept graph keys, which a flat network has none of

    def actor(
        self, shape: FlatShape, observationSpace: spaces.Dict, actions: int, graph: GraphSpec | None
    ) -> nn.Module:
        return MaskedActor(observationSpace, actions, shape.hidden, flatKeys(observationSpace, graph))

    def critic(self, shape: FlatShape, observationSpace: spaces.Dict, graph: GraphSpec | None) -> nn.Module:
        return Critic(observationSpace, shape.hidden, flatKeys(observationSpace, graph))
