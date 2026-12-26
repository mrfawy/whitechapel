"""A player's networks as options: its actor's kind and shape, and its critic's,
each under the role's prefix (--actor-net, --actor-hidden, --critic-layers; the
league's --jack-actor-net, a table [jack.actor] in its file). The options are
`net`, the kind (agents/networks/network_registry.py), the shape fields of
every registered kind (a kind takes the ones its shape has), and
`representation`, what the network reads (core/representation_registry.py).
A shape option left out takes the kind's default, and a critic's takes its
actor's value, so the critic has the actor's shape unless its options say
otherwise; a representation left out is the game's own, the actor's and the
critic's each their own kind of representation."""

import argparse
from dataclasses import fields, make_dataclass
from functools import cache
from typing import Any, get_type_hints

from thoth.agents.networks import DEFAULT_KIND, NETWORKS, NetworkSpec
from thoth.agents.networks.network_spec import AUXILIARY
from thoth.core.config_options import addOptions, optionFields, optionsOf
from thoth.core.option import HELP, option
from thoth.core.representation_names import DEFAULT_REPRESENTATION, RepresentationNames

ROLES = ("actor", "critic")
NET = "net"  # the option naming the kind
REPRESENTATION = "representation"  # the option naming what the network reads


@cache
def networkOptions() -> type:
    """The options of one network, as a config class for addOptions: `net`, then
    the registered kinds' shape fields (in the kinds' order, each once), every one
    None when left out."""
    options: dict[str, tuple[Any, Any]] = {
        NET: (str | None, option(default=None, helpText="{whose} {role}'s kind: " + ", ".join(NETWORKS.kinds())))
    }
    for kind in NETWORKS.kinds():
        shape = NETWORKS.family(kind).shape
        hints = get_type_hints(shape)
        for f in optionFields(shape):
            options.setdefault(f.name, (hints[f.name] | None, option(default=None, helpText=f.metadata[HELP])))
    options[REPRESENTATION] = (
        str | None,
        option(default=None, helpText="what {whose} {role} reads: one the game registers (left out: its own)"),
    )
    return make_dataclass("NetworkOptions", [(name, *typed) for name, typed in options.items()], frozen=True)


def networkSpec(actor: dict[str, Any], critic: dict[str, Any]) -> NetworkSpec:
    """The spec of an actor's options and its critic's, by option name. A critic's
    kind left out is the actor's, and so is each of its shape values its kind has."""
    criticKind = critic[NET] or actor[NET] or DEFAULT_KIND
    shared = {f.name for f in fields(NETWORKS.family(criticKind).shape)}
    own = {
        name: actor[name] if value is None and name in shared else value
        for name, value in critic.items()
        if name not in {NET, REPRESENTATION}
    }
    names = RepresentationNames(
        actor.get(REPRESENTATION) or DEFAULT_REPRESENTATION, critic.get(REPRESENTATION) or DEFAULT_REPRESENTATION
    )
    return _spec(actor, critic=_spec({NET: criticKind, **own}), representations=names)


def addNetworkOptions(parser: argparse.ArgumentParser, whose: str, prefix: str = "") -> None:
    """The actor's and the critic's options of `whose` networks (e.g. "the new
    player's"), under `prefix` if any (the league's jack: --jack-actor-net)."""
    for role in ROLES:
        addOptions(parser, networkOptions(), prefix=rolePrefix(prefix, role), whose=whose, role=role)


def networkSpecOf(args: argparse.Namespace, prefix: str = "") -> NetworkSpec:
    """The NetworkSpec the parsed options name (those under `prefix`, if any)."""
    actor, critic = (optionsOf(networkOptions(), args, prefix=rolePrefix(prefix, role)) for role in ROLES)
    return networkSpec(actor, critic)


def actorAuxiliaryOf(args: argparse.Namespace, prefix: str = "") -> bool | None:
    """Whether the actor's options turn its auxiliary heads on or off (under
    `prefix`, if any); None when they don't say."""
    return optionsOf(networkOptions(), args, prefix=rolePrefix(prefix, ROLES[0]))[AUXILIARY]


def rolePrefix(prefix: str, role: str) -> str:
    """The options' prefix of a role: actor, or jack-actor under prefix jack."""
    return f"{prefix}-{role}" if prefix else role


def _spec(
    options: dict[str, Any],
    critic: NetworkSpec | None = None,
    representations: RepresentationNames = RepresentationNames(),
) -> NetworkSpec:
    """One network's spec from its options: the values given, the rest its kind's defaults."""
    values = {name: value for name, value in options.items() if name not in {NET, REPRESENTATION} and value is not None}
    return NetworkSpec.of(options[NET] or DEFAULT_KIND, critic, representations, **values)
