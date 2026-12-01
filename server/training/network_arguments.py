"""The command-line options for a network's kind and shape, shared by the
training, curriculum and league commands. Their defaults are NetworkSpec's."""

import argparse

from rl.networks import NetworkKind, NetworkSpec
from rl.networks.network_spec import FLAT_HIDDEN, GRAPH_HIDDEN, GRAPH_LAYERS


def addNetworkArguments(parser: argparse.ArgumentParser, whose: str) -> None:
    """--net, --hidden and --layers, for `whose` network (e.g. "the new network's")."""
    parser.add_argument(
        "--net",
        choices=[k.value for k in NetworkKind],
        default=NetworkSpec().kind.value,
        help=f"{whose} kind: mlp (flat, B6), gnn (R3: neighbours averaged) or gat (R3: GATv2 attention)",
    )
    parser.add_argument(
        "--hidden", type=int, default=None, help=f"{whose} width (default: {GRAPH_HIDDEN}, mlp {FLAT_HIDDEN})"
    )
    parser.add_argument(
        "--layers",
        type=int,
        default=None,
        help=f"{whose} message-passing layers (default: {GRAPH_LAYERS}; 0: the per-node head; mlp: none)",
    )


def networkSpecOf(args: argparse.Namespace) -> NetworkSpec:
    """The NetworkSpec the parsed --net, --hidden and --layers name."""
    return NetworkSpec(NetworkKind(args.net), args.hidden, args.layers)
