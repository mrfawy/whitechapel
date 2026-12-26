from dataclasses import dataclass, fields, replace
from typing import Any

from torch import nn

from thoth.agents.networks.network_registry import NETWORKS
from thoth.core.representation_names import DEFAULT_REPRESENTATION, RepresentationNames
from thoth.core.represented_side import RepresentedSide
from thoth.core.side import Side

DEFAULT_KIND = "gnn"  # a player's network unless its options name another
AUXILIARY = "auxiliary"  # the shape field of a kind that can have auxiliary heads (gnn/graph_shape.py)


@dataclass(frozen=True)
class NetworkSpec:
    """Which networks a player gets: the actor's kind and shape, and the
    critic's. Training and the league take one and hand it on
    without looking inside, so the networks are swapped here and nowhere else.

    `kind` is a registered kind of network (network_registry.py: mlp, gnn,
    gat, or a plugin's), which says what its `shape` is (None: the kind's
    defaults), how a checkpoint keeps it and what it builds. `critic` is the
    critic's own spec when it differs, and None when the critic is the actor's
    kind and shape. The two are separate networks either way (PPO trains both;
    only the actor plays). `representations` are what the two read
    (core/representation_registry.py), the game's own by default: the
    player's, kept on its top spec (a critic's own spec has the defaults)."""

    kind: str = DEFAULT_KIND
    shape: Any = None
    critic: "NetworkSpec | None" = None
    representations: RepresentationNames = RepresentationNames()

    def __post_init__(self):
        family = NETWORKS.family(self.kind)
        if self.shape is None:
            object.__setattr__(self, "shape", family.shape())
        elif not isinstance(self.shape, family.shape):
            raise TypeError(f"a {self.kind} network's shape is a {family.shape.__name__}, not {self.shape!r}")
        if self.critic is None:
            return
        if self.critic.critic is not None or not self.critic.representations.isDefault:
            raise ValueError("a critic's spec has no critic of its own, and its representations are the player's")
        if self.critic == self.actor:  # a critic of the actor's shape is no critic of its own: one spec, one name
            object.__setattr__(self, "critic", None)

    @classmethod
    def of(
        cls,
        kind: str = DEFAULT_KIND,
        critic: "NetworkSpec | None" = None,
        representations: RepresentationNames = RepresentationNames(),
        **values: Any,
    ) -> "NetworkSpec":
        """The spec of a `kind` network whose shape has these values (the rest
        its defaults); a value its shape has no field for is an error."""
        shape = NETWORKS.family(kind).shape
        names = [f.name for f in fields(shape)]
        unknown = sorted(set(values) - set(names))
        if unknown:
            raise ValueError(f"a {kind} network has no {', '.join(unknown)}: its shape is {', '.join(names)}")
        return cls(kind, shape(**values), critic, representations)

    def withAuxiliary(self, *, auxiliary: bool) -> "NetworkSpec":
        """This spec with the actor's auxiliary heads on or off,
        the rest as it is: the one change a trained network takes, since the heads
        never play. A kind whose shape has no heads (mlp) has them off, and can't have them on."""
        if AUXILIARY in {f.name for f in fields(self.shape)}:
            return replace(self, shape=replace(self.shape, **{AUXILIARY: auxiliary}))
        if auxiliary:
            raise ValueError(f"a {self.kind} network has no auxiliary heads")
        return self

    @property
    def actor(self) -> "NetworkSpec":
        """The actor's kind and shape alone."""
        return NetworkSpec(self.kind, self.shape)

    @property
    def criticShape(self) -> "NetworkSpec":
        """The critic's kind and shape: its own, or the actor's."""
        return self.critic if self.critic is not None else self.actor

    @property
    def name(self) -> str:
        """The whole shape: "gnn2x64", "gnn2x32h128" (heads 128 wide),
        "gnn2x64h128x3" (heads of 3 layers), "gat3x64", "mlp256"; a critic of its
        own shape follows the actor's after a "+": "gnn2x64h64+gnn2x32"."""
        if self.critic is not None:
            return f"{self.actor.name}+{self.critic.name}{self._readName}"
        return self.kind + NETWORKS.family(self.kind).shapeName(self.shape) + self._readName

    @property
    def label(self) -> str:
        """Short, for run names: "mlp", "gnn3", "gat2", "gnn2h64", "gnn2h64x3";
        "gnn2h64+gnn2" with a critic of its own shape."""
        if self.critic is not None:
            return f"{self.actor.label}+{self.critic.label}{self._readName}"
        return self.kind + NETWORKS.family(self.kind).shapeLabel(self.shape) + self._readName

    @property
    def _readName(self) -> str:
        """The representations' names when they aren't the game's own: "@history",
        "@history/truth" (the actor's, then the critic's)."""
        names = self.representations
        if names.isDefault:
            return ""
        return f"@{names.actor}" + (f"/{names.critic}" if names.critic != DEFAULT_REPRESENTATION else "")

    def build(self, side: Side) -> tuple[nn.Module, nn.Module]:
        """A new (actor, critic) for `side` of these kinds and shapes, with random
        weights, sized by its representations: the actor from its observation
        and graph, the critic from its own input and graph."""
        represented = RepresentedSide(side, self.representations)
        critic = self.criticShape
        return (
            NETWORKS.family(self.kind).actor(
                self.shape, represented.actorSpace, represented.actionCount, represented.actorGraph()
            ),
            NETWORKS.family(critic.kind).critic(critic.shape, represented.criticSpace, represented.criticGraph()),
        )
