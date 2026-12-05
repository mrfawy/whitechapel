"""The command-line options for a network's kind and shape, shared by the
training, curriculum and league commands. Their defaults are NetworkSpec's."""

import argparse

from whitechapel.agents.networks import NetworkKind, NetworkSpec
from whitechapel.agents.networks.network_spec import (
    FLAT_HIDDEN,
    GRAPH_HEAD_LAYERS,
    GRAPH_HEAD_WIDTH,
    GRAPH_HIDDEN,
    GRAPH_LAYERS,
)


def addNetworkArguments(parser: argparse.ArgumentParser, whose: str, prefix: str = "") -> None:
    """--net, --hidden, --layers, --head-width and --head-layers, for `whose` network (e.g. "the new network's");
    with a prefix, --<prefix>-net and so on (the league's --jack-net)."""
    flag = f"--{prefix}-" if prefix else "--"
    parser.add_argument(
        f"{flag}net",
        choices=[k.value for k in NetworkKind],
        default=NetworkSpec().kind.value,
        help=f"{whose} kind: mlp (flat, B6), gnn (R3: neighbours averaged) or gat (R3: GATv2 attention)",
    )
    parser.add_argument(
        f"{flag}hidden", type=int, default=None, help=f"{whose} width (default: {GRAPH_HIDDEN}, mlp {FLAT_HIDDEN})"
    )
    parser.add_argument(
        f"{flag}layers",
        type=int,
        default=None,
        help=f"{whose} message-passing layers (default: {GRAPH_LAYERS}; 0: the per-node head; mlp: none)",
    )
    parser.add_argument(
        f"{flag}head-width",
        type=int,
        default=None,
        help=f"{whose} head width: hidden layers of it after the graph layers (default: {GRAPH_HEAD_WIDTH}, small)",
    )
    parser.add_argument(
        f"{flag}head-layers",
        type=int,
        default=None,
        help=f"{whose} hidden layers in each head with a width (default: {GRAPH_HEAD_LAYERS})",
    )


def networkSpecOf(args: argparse.Namespace, prefix: str = "") -> NetworkSpec:
    """The NetworkSpec the parsed network flags name (or those with `prefix`)."""
    start = f"{prefix}_" if prefix else ""
    return NetworkSpec(
        NetworkKind(getattr(args, start + "net")),
        getattr(args, start + "hidden"),
        getattr(args, start + "layers"),
        getattr(args, start + "head_width"),
        getattr(args, start + "head_layers"),
    )
