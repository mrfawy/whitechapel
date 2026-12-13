"""The kinds of network, by name. A NetworkFamily (network_family.py) registers
itself, and a NetworkSpec names its kind:

    @NETWORKS.register("gnn")
    class GnnFamily(GraphFamily): ...

    family = NETWORKS.family("gnn")

The name is what a checkpoint records as its "net" and what --actor-net takes,
so a registered name never changes. A package names the module that registers
its kinds in the "whitechapel.networks" entry points (core/registry.py): this
one, whitechapel.agents.networks (mlp, gnn, gat); another package may add its
own."""

from collections.abc import Callable
from typing import TypeVar

from whitechapel.agents.networks.network_family import NetworkFamily
from whitechapel.core.registry import Registry

FamilyClass = TypeVar("FamilyClass", bound=Callable[[], NetworkFamily])


NETWORKS_GROUP = "whitechapel.networks"


class NetworkRegistry(Registry[str, Callable[[], NetworkFamily]]):
    """The kinds of network, each a NetworkFamily class under its name."""

    def __init__(self):
        super().__init__("network", NETWORKS_GROUP)

    def register(self, name: str) -> Callable[[FamilyClass], FamilyClass]:
        """A class decorator: the family is the kind of network called `name`."""

        def register(cls: FamilyClass) -> FamilyClass:
            self.add(name, cls)
            return cls

        return register

    def family(self, kind: str) -> NetworkFamily:
        """The kind of network registered as `kind`."""
        return self.get(kind)()

    def kinds(self) -> list[str]:
        """Every registered kind's name, sorted."""
        return sorted(self.registeredKeys())


NETWORKS = NetworkRegistry()
