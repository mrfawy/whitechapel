"""The probes, by name (doc/telemetry.md, "Probes"). A Probe subclass
registers itself, and the `probe` command or a config's [probes] section
names it:

    @PROBES.register("agreement")
    class Agreement(Probe): ...

    probe = PROBES.probe("agreement").withSettings(["--players", "heuristic"])

A package names the modules that register its probes in the
"whitechapel.probes" entry points (core/registry.py): the probes package its
game-agnostic ones (whitechapel.probes.first_probes), a game's package its own
(Whitechapel's: whitechapel.env.rl.probes). The framework is here, without
torch: a probe asks a network only through its context's `player`."""

from collections.abc import Callable
from typing import TypeVar

from whitechapel.core.registry import Registry
from whitechapel.telemetry.probe import Probe

ProbeClass = TypeVar("ProbeClass", bound=type[Probe])

PROBES_GROUP = "whitechapel.probes"


class ProbeRegistry(Registry[str, type[Probe]]):
    """The probes, each a Probe subclass under its name."""

    def __init__(self):
        super().__init__("probe", PROBES_GROUP)

    def register(self, name: str) -> Callable[[ProbeClass], ProbeClass]:
        """A class decorator: the class is the probe called `name`, which it then
        knows (`Probe.name`, the name its results carry)."""

        def register(cls: ProbeClass) -> ProbeClass:
            self.add(name, cls)
            cls.name = name
            return cls

        return register

    def probe(self, name: str) -> type[Probe]:
        """The probe registered as `name`."""
        return self.get(name)

    def names(self) -> list[str]:
        """Every registered probe's name, sorted."""
        return sorted(self.registeredKeys())


PROBES = ProbeRegistry()
