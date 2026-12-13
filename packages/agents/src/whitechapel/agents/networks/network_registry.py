"""The kinds of network, by name: a NetworkFamily (network_family.py) registers
itself with `@registerNetwork("gnn")`. The name is what a checkpoint records as
its "net" and what --actor-net takes, so a registered name never changes. This
package's kinds (mlp, gnn, gat) register when it is imported; a plugin package
(core/plugins.py) may add its own."""

from collections.abc import Callable
from typing import TypeVar

from whitechapel.agents.networks.network_family import NetworkFamily
from whitechapel.core.registry import Registry

NETWORKS: Registry[str, Callable[[], NetworkFamily]] = Registry("network")

FamilyClass = TypeVar("FamilyClass", bound=Callable[[], NetworkFamily])


def registerNetwork(name: str) -> Callable[[FamilyClass], FamilyClass]:
    """A class decorator: the family is the kind of network called `name`."""

    def register(cls: FamilyClass) -> FamilyClass:
        NETWORKS.register(name)(cls)
        return cls

    return register


def networkFamily(kind: str) -> NetworkFamily:
    """The kind of network registered as `kind`."""
    return NETWORKS.get(kind)()


def networkKinds() -> list[str]:
    """Every registered kind's name, sorted."""
    return sorted(NETWORKS.registeredKeys())
