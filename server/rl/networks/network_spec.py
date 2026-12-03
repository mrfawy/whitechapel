import re
from dataclasses import dataclass

from gymnasium import spaces
from torch import nn

from rl.networks.critic import Critic
from rl.networks.gnn import GraphActor, GraphCritic
from rl.networks.masked_actor import MaskedActor
from rl.networks.network_kind import NetworkKind
from rl.side import Side

# The network-shape defaults, here and nowhere else (doc/guidelines.md, one source of truth):
GRAPH_HIDDEN = 64  # a graph network's width
GRAPH_LAYERS = 3  # a graph network's message-passing layers (0: the plain per-node head)
FLAT_HIDDEN = 256  # the flat network's width (it has no message-passing layers)
GRAPH_HEAD = 0  # a graph network's head width (0: the small heads, see GraphActor and GraphCritic)


@dataclass(frozen=True, init=False)
class NetworkSpec:
    """Which network a player gets: its kind and its shape. Training, the
    curriculum and the league take one and hand it on without looking inside,
    so the network is swapped here and nowhere else.

    A width or layer count left out is the kind's default: graph networks 64
    wide with 3 layers, the flat network 256 wide.

    head: a graph network's head width. Its heads turn the node embeddings
    into move scores (actor) and a value (critic); with a width, each is two
    hidden layers of it, so the network combines what the message-passing
    layers gathered in more complex ways without seeing further across the
    board. 0 is the small heads."""

    kind: NetworkKind
    hidden: int
    layers: int
    head: int

    def __init__(
        self,
        kind: NetworkKind = NetworkKind.gnn,
        hidden: int | None = None,
        layers: int | None = None,
        head: int | None = None,
    ):
        if not isinstance(kind, NetworkKind):
            raise TypeError(f"a network kind is a NetworkKind, not {kind!r}")
        if head and not kind.isGraph:
            raise ValueError(f"the flat network has no heads to widen (head {head})")
        defaultHidden, defaultLayers = (GRAPH_HIDDEN, GRAPH_LAYERS) if kind.isGraph else (FLAT_HIDDEN, 0)
        object.__setattr__(self, "kind", kind)
        object.__setattr__(self, "hidden", defaultHidden if hidden is None else hidden)
        object.__setattr__(self, "layers", defaultLayers if layers is None else layers)
        object.__setattr__(self, "head", GRAPH_HEAD if head is None else head)

    @property
    def name(self) -> str:
        """The whole shape, read back by `parse`: "gnn2x64", "gnn2x32h128", "gat3x64", "mlp256"."""
        if not self.kind.isGraph:
            return f"{self.kind.value}{self.hidden}"
        return f"{self.kind.value}{self.layers}x{self.hidden}" + (f"h{self.head}" if self.head else "")

    @classmethod
    def parse(cls, name: str) -> "NetworkSpec":
        """The network a `name` stands for (an experiment's list of networks)."""
        graph = re.fullmatch(r"(gnn|gat)(\d+)x(\d+)(?:h(\d+))?", name)
        if graph:
            kind, layers, hidden, head = graph.groups()
            return cls(NetworkKind(kind), int(hidden), int(layers), int(head or 0))
        flat = re.fullmatch(r"mlp(\d+)", name)
        if flat:
            return cls(NetworkKind.mlp, int(flat.group(1)))
        raise ValueError(f"{name!r} is not a network: e.g. gnn2x64 (layers x width), gnn2x32h128 (heads 128), mlp256")

    @property
    def label(self) -> str:
        """Short, for run names: "mlp", "gnn3", "gat2", "gnn2h64"."""
        if not self.kind.isGraph:
            return self.kind.value
        return f"{self.kind.value}{self.layers}" + (f"h{self.head}" if self.head else "")

    def build(self, side: Side, observationSpace: spaces.Dict, actions: int) -> tuple[nn.Module, nn.Module]:
        """A new (actor, critic) of this kind and shape, with random weights."""
        if not self.kind.isGraph:
            return MaskedActor(observationSpace, actions, self.hidden), Critic(observationSpace, self.hidden)
        aggregation = self.kind.aggregation
        return (
            GraphActor(observationSpace, side, self.hidden, self.layers, aggregation, self.head),
            GraphCritic(observationSpace, self.hidden, self.layers, aggregation, self.head),
        )
