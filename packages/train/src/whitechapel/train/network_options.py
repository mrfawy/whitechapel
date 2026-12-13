"""A player's networks as options: its actor's shape and its critic's, each a
NetworkOptions added under the role's prefix (--actor-hidden, --critic-layers;
the league's --jack-actor-net, a table [jack.actor] in its file). An option left
out takes NetworkSpec's default, and a critic's takes its actor's value, so the
critic has the actor's shape unless its options say otherwise. The training,
warm-up and league commands take one shape; a network selection a grid of them
(`many`)."""

import argparse
from dataclasses import dataclass, fields

from whitechapel.agents.networks import NetworkKind, NetworkSpec
from whitechapel.core.config_options import addOptions, optionsOf
from whitechapel.core.option import option

ROLES = ("actor", "critic")


@dataclass(frozen=True)
class NetworkOptions:
    """One network's shape, an actor's or a critic's: None takes NetworkSpec's
    default (a critic's, its actor's value)."""

    net: NetworkKind | None = option(
        default=None,
        helpText="{whose} {role}'s kind: mlp (flat, B6), gnn (R3: neighbours averaged) or gat (R3: GATv2 attention)",
    )
    hidden: int | None = option(default=None, helpText="{whose} {role}'s width")
    layers: int | None = option(
        default=None, helpText="{whose} {role}'s message-passing layers (0: the per-node head; mlp: none)"
    )
    headWidth: int | None = option(
        default=None, helpText="{whose} {role}'s head width: hidden layers of it after the graph layers (0: small)"
    )
    headLayers: int | None = option(default=None, helpText="{whose} {role}'s hidden layers in each head with a width")

    def spec(self, critic: "NetworkOptions") -> NetworkSpec:
        """The spec of this actor with that critic, whose options left out take the actor's."""
        own = NetworkOptions(
            **{
                f.name: getattr(critic, f.name) if getattr(critic, f.name) is not None else getattr(self, f.name)
                for f in fields(NetworkOptions)
            }
        )
        return self._shape(critic=own._shape())

    def _shape(self, critic: NetworkSpec | None = None) -> NetworkSpec:
        kind = self.net if self.net is not None else NetworkSpec().kind
        return NetworkSpec(kind, self.hidden, self.layers, self.headWidth, self.headLayers, critic)


def addNetworkOptions(parser: argparse.ArgumentParser, whose: str, prefix: str = "", *, many: bool = False) -> None:
    """The actor's and the critic's options of `whose` networks (e.g. "the new
    player's"), under `prefix` if any (the league's jack: --jack-actor-net)."""
    for role in ROLES:
        addOptions(parser, NetworkOptions, prefix=rolePrefix(prefix, role), many=many, whose=whose, role=role)


def networkSpecOf(args: argparse.Namespace, prefix: str = "") -> NetworkSpec:
    """The NetworkSpec the parsed options name (those under `prefix`, if any)."""
    actor, critic = (
        NetworkOptions(**optionsOf(NetworkOptions, args, prefix=rolePrefix(prefix, role))) for role in ROLES
    )
    return actor.spec(critic)


def rolePrefix(prefix: str, role: str) -> str:
    """The options' prefix of a role: actor, or jack-actor under prefix jack."""
    return f"{prefix}-{role}" if prefix else role
