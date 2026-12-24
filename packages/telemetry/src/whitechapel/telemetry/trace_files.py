"""A trace on disk: two Parquet files next to each other, <base>.games.parquet
(a row per game) and <base>.decisions.parquet (a row per decision). Each one's
metadata says what it holds: the trace's name, its game and the game's
version (`Game.version`, which a replay checks), and the version of the
trace's own format (FORMAT_VERSION), so a reader knows the files it can read
(doc/guidelines.md, "Saved data")."""

import re
from dataclasses import asdict
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from whitechapel.telemetry.decision_row import DecisionRow
from whitechapel.telemetry.game_row import GameRow
from whitechapel.telemetry.trace import Trace
from whitechapel.telemetry.trace_columns import rowsOf, schemaOf
from whitechapel.telemetry.trace_summary import TraceSummary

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


def baseOf(path: Path) -> Path:
    """The trace's base path from either of its files, or from the base itself."""
    for suffix in (GAMES, DECISIONS):
        if path.name.endswith(suffix):
            return path.with_name(path.name.removesuffix(suffix))
    return path


def traceAt(path: Path) -> Path:
    """The base path of the trace `path` names (its base, or either of its files);
    ValueError when there is no trace there, nor a file of one."""
    base = baseOf(path)
    if not path.exists() and not gamesFile(base).exists():
        raise ValueError(f"there is no folder or trace at {path}")
    return base


def traceBases(folder: Path) -> list[Path]:
    """The base paths of the traces anywhere below `folder`, sorted with numbers in
    order (eval-512 before eval-1024)."""
    return sorted((baseOf(games) for games in folder.rglob("*" + GAMES)), key=_inNumberOrder)


def _inNumberOrder(path: Path) -> list[tuple[int, str]]:
    """A path's sort key: its text split into runs of digits (compared as numbers) and the rest."""
    return [(int(part), "") if part.isdigit() else (0, part) for part in re.split(r"(\d+)", str(path))]


def writeTrace(trace: Trace, base: Path) -> None:
    """The trace's two files (its folder made if need be)."""
    base.parent.mkdir(parents=True, exist_ok=True)
    metadata = {FORMAT: str(FORMAT_VERSION), TRACE: trace.name, GAME: trace.game, GAME_VERSION: str(trace.gameVersion)}
    _write(GameRow, trace.games, metadata, gamesFile(base))
    _write(DecisionRow, trace.decisions, metadata, decisionsFile(base))


def readTrace(base: Path) -> Trace:
    """The trace the two files at `base` hold; ValueError for files that aren't
    a trace's (or missing), or are of another format version than this code's."""
    _checkFiles(base)
    games, decisions = pq.read_table(gamesFile(base)), pq.read_table(decisionsFile(base))
    metadata = _traceMetadata(base, games.schema, decisions.schema)
    return Trace(
        metadata[TRACE],
        metadata[GAME],
        int(metadata[GAME_VERSION]),
        rowsOf(GameRow, games),
        rowsOf(DecisionRow, decisions),
    )


def readSummary(base: Path) -> TraceSummary:
    """What the two files at `base` hold, without reading the decisions (only
    their count): `readTrace`'s checks, for a listing of many traces."""
    _checkFiles(base)
    games = pq.read_table(gamesFile(base))
    metadata = _traceMetadata(base, games.schema, pq.read_schema(decisionsFile(base)))
    decisions = pq.read_metadata(decisionsFile(base)).num_rows
    return TraceSummary(metadata[TRACE], metadata[GAME], int(metadata[GAME_VERSION]), rowsOf(GameRow, games), decisions)


def _write(rowClass: type, rows: list, metadata: dict[str, str], file: Path) -> None:
    table = pa.Table.from_pylist([asdict(row) for row in rows], schema=schemaOf(rowClass, metadata))
    pq.write_table(table, file)


def _checkFiles(base: Path) -> None:
    """ValueError unless both of the trace's files are there."""
    for file in (gamesFile(base), decisionsFile(base)):
        if not file.is_file():
            raise ValueError(f"{base} is not a trace: there is no {file}")


def _traceMetadata(base: Path, games: pa.Schema, decisions: pa.Schema) -> dict[str, str]:
    """The trace's metadata, the same in both its files."""
    metadata = _metadata(games, gamesFile(base))
    if _metadata(decisions, decisionsFile(base)) != metadata:
        raise ValueError(f"{gamesFile(base)} and {decisionsFile(base)} are of different traces")
    return metadata


def _metadata(schema: pa.Schema, file: Path) -> dict[str, str]:
    """The trace's metadata in the file, checked: a trace's, of this code's format."""
    metadata = {key.decode(): value.decode() for key, value in (schema.metadata or {}).items()}
    if FORMAT not in metadata:
        raise ValueError(f"{file} is not a trace's file: no {FORMAT} in its metadata")
    if int(metadata[FORMAT]) != FORMAT_VERSION:
        raise ValueError(f"{file} is a trace of format {metadata[FORMAT]}; this code reads format {FORMAT_VERSION}")
    return metadata
