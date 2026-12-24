from pathlib import Path

from whitechapel.core.game import Game
from whitechapel.telemetry.trace import Trace
from whitechapel.telemetry.trace_files import gamesFile, readTrace, writeTrace

BOOTSTRAP = 0  # the generation the bootstrap's matches are traced under, before the first


class MatchTraces:
    """A league's matches traced (its telemetry on, doc/telemetry.md): each
    match's games added to the trace of the generation it is played in,
    traces/matches-<generation> in the league's folder (the bootstrap's:
    matches-0), and the trace written again after every match, so a crash
    leaves it with the matches played so far. A generation resumed after a
    crash continues the trace on disk."""

    def __init__(self, folder: Path, game: Game):
        self.folder, self.game = folder, game
        self.trace: Trace | None = None  # the generation's trace so far

    @staticmethod
    def traceName(generation: int) -> str:
        """The name of a generation's matches' trace."""
        return f"matches-{generation}"

    def base(self, generation: int) -> Path:
        """Where a generation's matches' trace is: its two files' base."""
        return self.folder / self.traceName(generation)

    def add(self, generation: int, match: Trace) -> None:
        """A match's games at the end of the generation's trace, written."""
        name, base = self.traceName(generation), self.base(generation)
        if self.trace is None or self.trace.name != name:
            self.trace = readTrace(base) if gamesFile(base).exists() else Trace.of(name, self.game)
        self.trace = Trace.joined(name, [self.trace, match])
        writeTrace(self.trace, base)
