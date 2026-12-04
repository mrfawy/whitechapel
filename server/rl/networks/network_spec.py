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
GRAPH_HEAD_WIDTH = 0  # a graph network's head width (0: the small heads, see GraphActor and GraphCritic)
GRAPH_HEAD_LAYERS = 2  # the hidden layers of a head with a width


@dataclass(frozen=True, init=False)
class NetworkSpec:
    """Which network a player gets: its kind and its shape. Training, the
    curriculum and the league take one and hand it on without looking inside,
    so the network is swapped here and nowhere else.

    A width or layer count left out is the kind's default: graph networks 64
    wide with 3 layers, the flat network 256 wide.

    headWidth, headLayers: a graph network's heads. They turn the node
    embeddings into move scores (actor) and a value (critic); with a width,
    each is `headLayers` hidden layers of it, so the network combines what the
    message-passing layers gathered in more complex ways without seeing further
    across the board. Width 0 is the small heads, which have no layers to set."""

    kind: NetworkKind
    hidden: int
    layers: int
    headWidth: int
    headLayers: int

    def __init__(
        self,
        kind: NetworkKind = NetworkKind.gnn,
        hidden: int | None = None,
        layers: int | None = None,
        headWidth: int | None = None,
        headLayers: int | None = None,
    ):
        if not isinstance(kind, NetworkKind):
            raise TypeError(f"a network kind is a NetworkKind, not {kind!r}")
        if headWidth and not kind.isGraph:
            raise ValueError(f"the flat network has no heads to widen (head width {headWidth})")
        if headLayers is not None and headLayers != GRAPH_HEAD_LAYERS and not headWidth:
            raise ValueError(f"head layers ({headLayers}) need a head width: the small heads have none to set")
        if headLayers is not None and headLayers < 1:
            raise ValueError(f"a head has at least one hidden layer, not {headLayers}")
        defaultHidden, defaultLayers = (GRAPH_HIDDEN, GRAPH_LAYERS) if kind.isGraph else (FLAT_HIDDEN, 0)
        object.__setattr__(self, "kind", kind)
        object.__setattr__(self, "hidden", defaultHidden if hidden is None else hidden)
        object.__setattr__(self, "layers", defaultLayers if layers is None else layers)
        object.__setattr__(self, "headWidth", GRAPH_HEAD_WIDTH if headWidth is None else headWidth)
        object.__setattr__(self, "headLayers", GRAPH_HEAD_LAYERS if headLayers is None else headLayers)

    @property
    def name(self) -> str:
        """The whole shape, read back by `parse`: "gnn2x64", "gnn2x32h128" (heads 128 wide),
        "gnn2x64h128x3" (heads of 3 layers), "gat3x64", "mlp256"."""
        if not self.kind.isGraph:
            return f"{self.kind.value}{self.hidden}"
        return f"{self.kind.value}{self.layers}x{self.hidden}{self._headName}"

    @classmethod
    def parse(cls, name: str) -> "NetworkSpec":
        """The network a `name` stands for (an experiment's list of networks)."""
        graph = re.fullmatch(r"(gnn|gat)(\d+)x(\d+)(?:h(\d+)(?:x(\d+))?)?", name)
        if graph:
            kind, layers, hidden, headWidth, headLayers = graph.groups()
            return cls(
                NetworkKind(kind),
                int(hidden),
                int(layers),
                int(headWidth or 0),
                int(headLayers) if headLayers else None,
            )
        flat = re.fullmatch(r"mlp(\d+)", name)
        if flat:
            return cls(NetworkKind.mlp, int(flat.group(1)))
        raise ValueError(
            f"{name!r} is not a network: e.g. gnn2x64 (layers x width), gnn2x32h128 (heads 128 wide), "
            "gnn2x64h128x3 (heads of 3 layers), mlp256"
        )

    @property
    def label(self) -> str:
        """Short, for run names: "mlp", "gnn3", "gat2", "gnn2h64", "gnn2h64x3"."""
        if not self.kind.isGraph:
            return self.kind.value
        return f"{self.kind.value}{self.layers}{self._headName}"

    @property
    def _headName(self) -> str:
        if not self.headWidth:
            return ""
        return f"h{self.headWidth}" + (f"x{self.headLayers}" if self.headLayers != GRAPH_HEAD_LAYERS else "")

    def build(self, side: Side, observationSpace: spaces.Dict, actions: int) -> tuple[nn.Module, nn.Module]:
        """A new (actor, critic) of this kind and shape, with random weights."""
        if not self.kind.isGraph:
            return MaskedActor(observationSpace, actions, self.hidden), Critic(observationSpace, self.hidden)
        aggregation = self.kind.aggregation
        return (
            GraphActor(observationSpace, side, self.hidden, self.layers, aggregation, self.headWidth, self.headLayers),
            GraphCritic(observationSpace, self.hidden, self.layers, aggregation, self.headWidth, self.headLayers),
        )
