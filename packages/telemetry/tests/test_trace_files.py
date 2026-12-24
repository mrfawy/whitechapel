"""A trace's two Parquet files (telemetry/trace_files.py): written and read back."""

import random

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from packages.telemetry.tests.toy_games import play, recorder
from whitechapel.telemetry.trace_files import (
    FORMAT,
    FORMAT_VERSION,
    baseOf,
    decisionsFile,
    gamesFile,
    readSummary,
    readTrace,
    traceBases,
    writeTrace,
)
from whitechapel.telemetry.trace_summary import TraceSummary
from whitechapel.toy.toy import GAME


def recorded(name: str):
    recording = recorder()
    recording.trace.name = name
    rng = random.Random(1)
    for seed in (1, None, 2):
        play(recording, rng, seed)
    return recording.trace


def test_a_trace_is_two_files_read_back_as_written(tmp_path):
    trace = recorded("eval-0")
    writeTrace(trace, tmp_path / "traces" / "eval-0")
    assert gamesFile(tmp_path / "traces" / "eval-0").name == "eval-0.games.parquet"
    assert pq.read_table(gamesFile(tmp_path / "traces" / "eval-0")).num_rows == 3
    assert pq.read_table(decisionsFile(tmp_path / "traces" / "eval-0")).num_rows == len(trace.decisions)
    assert readTrace(tmp_path / "traces" / "eval-0") == trace


def test_both_files_say_their_trace_its_game_the_games_version_and_their_format(tmp_path):
    writeTrace(recorded("eval-0"), tmp_path / "eval-0")
    for file in (gamesFile(tmp_path / "eval-0"), decisionsFile(tmp_path / "eval-0")):
        assert _text(pq.read_schema(file).metadata) == {
            FORMAT: str(FORMAT_VERSION),
            "trace": "eval-0",
            "game": "toy",
            "game-version": str(GAME.version),
        }


def test_a_file_without_a_traces_metadata_or_of_another_format_is_refused(tmp_path):
    base = tmp_path / "eval-0"
    writeTrace(recorded("eval-0"), base)
    games = pq.read_table(gamesFile(base))
    pq.write_table(games.replace_schema_metadata({}), gamesFile(base))
    with pytest.raises(ValueError, match="not a trace"):
        readTrace(base)
    pq.write_table(games.replace_schema_metadata({**_text(games.schema.metadata), FORMAT: "99"}), gamesFile(base))
    with pytest.raises(ValueError, match="format 99"):
        readTrace(base)


def _text(metadata: dict[bytes, bytes] | None) -> dict[str, str]:
    return {key.decode(): value.decode() for key, value in (metadata or {}).items()}


def test_an_empty_trace_is_written_and_read_back(tmp_path):
    trace = recorder().trace
    writeTrace(trace, tmp_path / "eval-0")
    assert readTrace(tmp_path / "eval-0") == trace and trace.game == GAME.name
    assert isinstance(pq.read_table(gamesFile(tmp_path / "eval-0")).schema.field("players").type, pa.MapType)


def test_a_trace_is_named_by_its_base_path_or_either_of_its_files(tmp_path):
    base = tmp_path / "traces" / "eval-512"
    assert baseOf(gamesFile(base)) == baseOf(decisionsFile(base)) == baseOf(base) == base


def test_the_traces_below_a_folder_are_found_at_any_depth_sorted(tmp_path):
    deep, second, first = tmp_path / "b" / "traces" / "eval-1", tmp_path / "a" / "eval-10", tmp_path / "a" / "eval-2"
    for base in (deep, second, first):
        writeTrace(recorded(base.name), base)
    assert traceBases(tmp_path) == [first, second, deep]  # a/ before b/, and eval-2 before eval-10


def test_a_summary_is_the_trace_without_its_decisions_but_their_count(tmp_path):
    trace = recorded("eval-0")
    writeTrace(trace, tmp_path / "eval-0")
    assert readSummary(tmp_path / "eval-0") == TraceSummary(
        "eval-0", "toy", GAME.version, trace.games, len(trace.decisions)
    )


def test_a_trace_missing_a_file_is_refused(tmp_path):
    writeTrace(recorded("eval-0"), tmp_path / "eval-0")
    decisionsFile(tmp_path / "eval-0").unlink()
    for read in (readTrace, readSummary):
        with pytest.raises(ValueError, match="is not a trace: there is no .*eval-0.decisions.parquet"):
            read(tmp_path / "eval-0")


def test_traces_below_a_folder_list_in_number_order(tmp_path):
    for name in ("eval-1024", "eval-0", "eval-512"):
        (tmp_path / f"{name}.games.parquet").touch()
    assert [base.name for base in traceBases(tmp_path)] == ["eval-0", "eval-512", "eval-1024"]
