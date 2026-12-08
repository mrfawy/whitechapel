"""The command-line options for a player's networks, the actor's and the
critic's, shared by the training, curriculum and league commands. Their
defaults are NetworkSpec's, and a critic option left out takes the actor's
value, so the critic has the actor's shape unless its options say otherwise.
In a config file they are the [actor] and [critic] tables ([jack.actor] in the
league's)."""

import argparse

from whitechapel.agents.networks import NetworkKind, NetworkSpec
from whitechapel.agents.networks.network_spec import (
    FLAT_HIDDEN,
    GRAPH_HEAD_LAYERS,
    GRAPH_HEAD_WIDTH,
    GRAPH_HIDDEN,
    GRAPH_LAYERS,
)

ROLES = ("actor", "critic")
FIELDS = ("net", "hidden", "layers", "head_width", "head_layers")


def addNetworkArguments(parser: argparse.ArgumentParser, whose: str, prefix: str = "") -> None:
    """--actor-net, --actor-hidden, --actor-layers, --actor-head-width and
    --actor-head-layers for `whose` actor (e.g. "the new player's"), and the
    same --critic- options for its critic; with a prefix, --<prefix>-actor-net
    and so on (the league's --jack-actor-net)."""
    for role in ROLES:
        flag = f"--{prefix}-{role}-" if prefix else f"--{role}-"
        same = " (default: the actor's)" if role == "critic" else ""
        parser.add_argument(
            f"{flag}net",
            choices=[k.value for k in NetworkKind],
            default=NetworkSpec().kind.value if role == "actor" else None,
            help=f"{whose} {role}'s kind: mlp (flat, B6), gnn (R3: neighbours averaged) or gat (R3: GATv2 attention)"
            + same,
        )
        parser.add_argument(
            f"{flag}hidden",
            type=int,
            default=None,
            help=f"{whose} {role}'s width (default: {GRAPH_HIDDEN}, mlp {FLAT_HIDDEN})" + same,
        )
        parser.add_argument(
            f"{flag}layers",
            type=int,
            default=None,
            help=f"{whose} {role}'s message-passing layers (default: {GRAPH_LAYERS}; 0: the per-node head; mlp: none)"
            + same,
        )
        parser.add_argument(
            f"{flag}head-width",
            type=int,
            default=None,
            help=f"{whose} {role}'s head width: hidden layers of it after the graph layers "
            f"(default: {GRAPH_HEAD_WIDTH}, small)" + same,
        )
        parser.add_argument(
            f"{flag}head-layers",
            type=int,
            default=None,
            help=f"{whose} {role}'s hidden layers in each head with a width (default: {GRAPH_HEAD_LAYERS})" + same,
        )


def networkSpecOf(args: argparse.Namespace, prefix: str = "") -> NetworkSpec:
    """The NetworkSpec the parsed network options name (or those with `prefix`)."""
    start = f"{prefix}_" if prefix else ""
    actor = [getattr(args, f"{start}actor_{field}") for field in FIELDS]
    critic = [getattr(args, f"{start}critic_{field}") for field in FIELDS]
    return specOf(actor, critic)


def specOf(actor: list, critic: list) -> NetworkSpec:
    """The spec of an actor's options and a critic's, in FIELDS' order; a critic
    option that is None takes the actor's value."""
    own = [mine if mine is not None else theirs for mine, theirs in zip(critic, actor, strict=True)]
    return _shape(actor, critic=_shape(own))


def _shape(values: list, critic: NetworkSpec | None = None) -> NetworkSpec:
    kind, hidden, layers, headWidth, headLayers = values
    return NetworkSpec(NetworkKind(kind), hidden, layers, headWidth, headLayers, critic)
