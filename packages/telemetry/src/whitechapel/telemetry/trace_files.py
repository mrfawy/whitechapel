"""A trace on disk: two Parquet files next to each other, <base>.games.parquet
(a row per game) and <base>.decisions.parquet (a row per decision). Each one's
metadata says what it holds: the trace's name, its game and the game's
version (`Game.version`, which a replay checks), and the version of the
trace's own format (FORMAT_VERSION), so a reader knows the files it can read
(doc/guidelines.md, "Saved data")."""

from dataclasses import asdict
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from whitechapel.telemetry.decision_row import DecisionRow
from whitechapel.telemetry.game_row import GameRow
from whitechapel.telemetry.trace import Trace
from whitechapel.telemetry.trace_columns import rowsOf, schemaOf

FORMAT_VERSION = 1  # the trace files' columns and metadata: raised when they change
GAMES, DECISIONS = ".games.parquet", ".decisions.parquet"  # a trace's two files, after its base name
# the metadata keys
FORMAT, TRACE, GAME, GAME_VERSION = "telemetry-format", "trace", "game", "game-version"


def gamesFile(base: Path) -> Path:
    """The file of the trace's games."""
    return base.with_name(base.name + GAMES)


def decisionsFile(base: Path) -> Path:
    """The file of the trace's decisions."""
    return base.with_name(base.name + DECISIONS)


def writeTrace(trace: Trace, base: Path) -> None:
    """The trace's two files (its folder made if need be)."""
    base.parent.mkdir(parents=True, exist_ok=True)
    metadata = {FORMAT: str(FORMAT_VERSION), TRACE: trace.name, GAME: trace.game, GAME_VERSION: str(trace.gameVersion)}
    _write(GameRow, trace.games, metadata, gamesFile(base))
    _write(DecisionRow, trace.decisions, metadata, decisionsFile(base))


def readTrace(base: Path) -> Trace:
    """The trace the two files at `base` hold; ValueError for files that aren't
    a trace's, or are of another format version than this code's."""
    games, decisions = pq.read_table(gamesFile(base)), pq.read_table(decisionsFile(base))
    metadata = _metadata(games, gamesFile(base))
    if _metadata(decisions, decisionsFile(base)) != metadata:
        raise ValueError(f"{gamesFile(base)} and {decisionsFile(base)} are of different traces")
    return Trace(
        metadata[TRACE],
        metadata[GAME],
        int(metadata[GAME_VERSION]),
        rowsOf(GameRow, games),
        rowsOf(DecisionRow, decisions),
    )


def _write(rowClass: type, rows: list, metadata: dict[str, str], file: Path) -> None:
    table = pa.Table.from_pylist([asdict(row) for row in rows], schema=schemaOf(rowClass, metadata))
    pq.write_table(table, file)


def _metadata(table: pa.Table, file: Path) -> dict[str, str]:
    """The trace's metadata in the file, checked: a trace's, of this code's format."""
    metadata = {key.decode(): value.decode() for key, value in (table.schema.metadata or {}).items()}
    if FORMAT not in metadata:
        raise ValueError(f"{file} is not a trace's file: no {FORMAT} in its metadata")
    if int(metadata[FORMAT]) != FORMAT_VERSION:
        raise ValueError(f"{file} is a trace of format {metadata[FORMAT]}; this code reads format {FORMAT_VERSION}")
    return metadata
