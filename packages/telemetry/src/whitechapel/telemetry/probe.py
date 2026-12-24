from abc import ABC, abstractmethod
from collections.abc import Sequence
from typing import Any, ClassVar, Self

from whitechapel.telemetry.no_options import NoOptions
from whitechapel.telemetry.probe_context import ProbeContext
from whitechapel.telemetry.probe_result import ProbeResult
from whitechapel.telemetry.probe_settings import plainSettings, settingsOf


class Probe(ABC):
    """A question about traced games (doc/telemetry.md, "Probes"), answered
    over one trace: it reads the trace and replays the positions it needs,
    asking the game or a player there (`ProbeContext`); it never writes to a
    trace and never plays new games.

    A kind of probe is a subclass registered by name (`@PROBES.register(name)`,
    telemetry/probe_registry.py), whose docstring's first line is its question;
    `options` is its settings' class (a frozen dataclass of `option` fields;
    NoOptions: none) and `result` its result's class (a ProbeResult), which
    reads a saved result back. An instance is the probe with its settings."""

    name: ClassVar[str] = ""  # the name it is registered under, which @PROBES.register sets
    options: ClassVar[type] = NoOptions
    result: ClassVar[type[ProbeResult]]

    def __init__(self, settings: Any):
        if not isinstance(settings, self.options):
            raise ValueError(f"probe {self.name}'s settings are a {self.options.__name__}, not {settings!r}")
        self.settings = settings

    @classmethod
    def withSettings(cls, arguments: Sequence[str]) -> Self:
        """The probe with the settings `arguments` give (`--players heuristic`),
        the others at their defaults; ValueError for a setting it doesn't have."""
        return cls(settingsOf(cls.options, arguments, owner=f"probe {cls.name}"))

    @classmethod
    def question(cls) -> str:
        """The question it answers: its docstring's first paragraph, on one line."""
        paragraph = (cls.__doc__ or "").strip().split("\n\n")[0]
        return " ".join(paragraph.split())

    @abstractmethod
    def measure(self, context: ProbeContext) -> ProbeResult:
        """Its answer over the context's trace."""

    def resultFields(self, context: ProbeContext) -> dict[str, Any]:
        """The fields every result starts with (ProbeResult's): this probe and
        its settings, and the trace it measured."""
        trace = context.trace
        return {
            "probe": self.name,
            "settings": plainSettings(self.settings),
            "trace": trace.name,
            "game": trace.game,
            "gameVersion": trace.gameVersion,
        }
