from dataclasses import dataclass

from gymnasium import spaces
from torch import nn

from whitechapel.agents.networks.critic import Critic
from whitechapel.agents.networks.gnn import GraphActor, GraphCritic
from whitechapel.agents.networks.masked_actor import MaskedActor
from whitechapel.agents.networks.network_kind import NetworkKind
from whitechapel.agents.networks.tensors import flatKeys
from whitechapel.core.graph_spec import GraphSpec

# The network-shape defaults, here and nowhere else (doc/guidelines.md, one source of truth):
GRAPH_HIDDEN = 64  # a graph network's width
GRAPH_LAYERS = 3  # a graph network's message-passing layers (0: the plain per-node head)
FLAT_HIDDEN = 256  # the flat network's width (it has no message-passing layers)
GRAPH_HEAD_WIDTH = 0  # a graph network's head width (0: the small heads, see GraphActor and GraphCritic)
GRAPH_HEAD_LAYERS = 2  # the hidden layers of a head with a width


@dataclass(frozen=True, init=False)
class NetworkSpec:
    """Which networks a player gets: the actor's kind and shape, and the
    critic's. Training, the curriculum and the league take one and hand it on
    without looking inside, so the networks are swapped here and nowhere else.

    The fields are the actor's; `critic` is the critic's own spec when its shape
    differs, and None when the critic has the actor's shape. The two are
    separate networks either way (PPO trains both; only the actor plays).

    A width or layer count left out is the kind's default: graph networks 64
    wide with 3 layers, the flat network 256 wide.

    headWidth, headLayers: a graph network's heads. They turn the node
    embeddings into move scores (actor) or a value (critic); with a width, each
    is `headLayers` hidden layers of it, so the network combines what the
    message-passing layers gathered in more complex ways without seeing further
    across the board. Width 0 is the small heads, which have no layers to set."""

    kind: NetworkKind
    hidden: int
    layers: int
    headWidth: int
    headLayers: int
    critic: "NetworkSpec | None"

    def __init__(
        self,
        kind: NetworkKind = NetworkKind.gnn,
        hidden: int | None = None,
        layers: int | None = None,
        headWidth: int | None = None,
        headLayers: int | None = None,
        critic: "NetworkSpec | None" = None,
    ):
        if not isinstance(kind, NetworkKind):
            raise TypeError(f"a network kind is a NetworkKind, not {kind!r}")
        if headWidth and not kind.isGraph:
            raise ValueError(f"the flat network has no heads to widen (head width {headWidth})")
        if headLayers is not None and headLayers != GRAPH_HEAD_LAYERS and not headWidth:
            raise ValueError(f"head layers ({headLayers}) need a head width: the small heads have none to set")
        if headLayers is not None and headLayers < 1:
            raise ValueError(f"a head has at least one hidden layer, not {headLayers}")
        if critic is not None and critic.critic is not None:
            raise ValueError("a critic's spec has no critic of its own")
        defaultHidden, defaultLayers = (GRAPH_HIDDEN, GRAPH_LAYERS) if kind.isGraph else (FLAT_HIDDEN, 0)
        object.__setattr__(self, "kind", kind)
        object.__setattr__(self, "hidden", defaultHidden if hidden is None else hidden)
        object.__setattr__(self, "layers", defaultLayers if layers is None else layers)
        object.__setattr__(self, "headWidth", GRAPH_HEAD_WIDTH if headWidth is None else headWidth)
        object.__setattr__(self, "headLayers", GRAPH_HEAD_LAYERS if headLayers is None else headLayers)
        # a critic of the actor's shape is no critic of its own: one spec, one name
        object.__setattr__(self, "critic", None if critic is not None and critic._shape == self._shape else critic)

    @property
    def _shape(self) -> tuple:
        return self.kind, self.hidden, self.layers, self.headWidth, self.headLayers

    @property
    def actor(self) -> "NetworkSpec":
        """The actor's shape alone."""
        return NetworkSpec(self.kind, self.hidden, self.layers, self.headWidth, self.headLayers)

    @property
    def criticShape(self) -> "NetworkSpec":
        """The critic's shape: its own, or the actor's."""
        return self.critic if self.critic is not None else self.actor

    @property
    def name(self) -> str:
        """The whole shape: "gnn2x64", "gnn2x32h128" (heads 128 wide),
        "gnn2x64h128x3" (heads of 3 layers), "gat3x64", "mlp256"; a critic of its
        own shape follows the actor's after a "+": "gnn2x64h64+gnn2x32"."""
        if self.critic is not None:
            return f"{self.actor.name}+{self.critic.name}"
        if not self.kind.isGraph:
            return f"{self.kind.value}{self.hidden}"
        return f"{self.kind.value}{self.layers}x{self.hidden}{self._headName}"

    @property
    def label(self) -> str:
        """Short, for run names: "mlp", "gnn3", "gat2", "gnn2h64", "gnn2h64x3";
        "gnn2h64+gnn2" with a critic of its own shape."""
        if self.critic is not None:
            return f"{self.actor.label}+{self.critic.label}"
        if not self.kind.isGraph:
            return self.kind.value
        return f"{self.kind.value}{self.layers}{self._headName}"

    @property
    def _headName(self) -> str:
        if not self.headWidth:
            return ""
        return f"h{self.headWidth}" + (f"x{self.headLayers}" if self.headLayers != GRAPH_HEAD_LAYERS else "")

    def build(
        self, observationSpace: spaces.Dict, actions: int, graph: GraphSpec | None
    ) -> tuple[nn.Module, nn.Module]:
        """A new (actor, critic) of these shapes, with random weights. A graph
        network reads the side's observation as `graph` (`Game.graph`)."""
        return self._actor(observationSpace, actions, graph), self.criticShape._critic(observationSpace, graph)

    def _actor(self, observationSpace: spaces.Dict, actions: int, graph: GraphSpec | None) -> nn.Module:
        if not self.kind.isGraph:
            keys = flatKeys(observationSpace, graph)  # a graph's order, when the game has one
            return MaskedActor(observationSpace, actions, self.hidden, keys)
        return GraphActor(
            observationSpace,
            self._graph(graph),
            actions,
            self.hidden,
            self.layers,
            self.kind.aggregation,
            self.headWidth,
            self.headLayers,
        )

    def _critic(self, observationSpace: spaces.Dict, graph: GraphSpec | None) -> nn.Module:
        if not self.kind.isGraph:
            return Critic(observationSpace, self.hidden, flatKeys(observationSpace, graph))
        return GraphCritic(
            observationSpace,
            self._graph(graph),
            self.hidden,
            self.layers,
            self.kind.aggregation,
            self.headWidth,
            self.headLayers,
        )

    def _graph(self, graph: GraphSpec | None) -> GraphSpec:
        if graph is None:
            raise ValueError(f"a {self.name} network needs the game's observations as a graph")
        return graph
