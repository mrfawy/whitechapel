from dataclasses import dataclass

from whitechapel.telemetry.game_row import GameRow


@dataclass(frozen=True)
class TraceSummary:
    """A trace without its decisions, only their count (`readSummary`,
    telemetry/trace_files.py): what a listing of many traces shows, read
    without the decisions file's rows."""

    name: str
    game: str
    gameVersion: int
    games: list[GameRow]
    decisions: int
