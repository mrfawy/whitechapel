"""A probe's result saved beside its trace and read back as its own class,
found by the probe's name it carries (telemetry/result_files.py)."""

import pytest

from packages.telemetry.tests.fakes import Decisions, DecisionsOptions, Games, fakeProbes
from packages.telemetry.tests.probe_traces import toyContext
from whitechapel.telemetry.no_options import NoOptions
from whitechapel.telemetry.result_files import readResult, resultPath, writeResult


def test_a_result_goes_in_its_traces_folder_under_its_probe(tmp_path):
    base = tmp_path / "run" / "traces" / "eval-2"
    assert resultPath(base, "moved") == tmp_path / "run" / "traces" / "probes" / "moved" / "eval-2.json"


def test_a_result_reads_back_equal_as_its_probes_result_class(tmp_path):
    probes, context = fakeProbes(), toyContext()
    base = tmp_path / "traces" / "eval-0"
    for probe in (Decisions(DecisionsOptions(sides=["chaser"])), Games(NoOptions())):
        result = probe.measure(context)
        read = readResult(writeResult(result, base), probes=probes)
        assert type(read) is type(result) and read == result


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ('{"games": 3}', "it names no probe"),
        ("not json", "is not a probe's result"),
        ('{"probe": "games", "games": 3}', "not a GamesResult"),
    ],
)
def test_a_file_that_isnt_a_result_is_refused(tmp_path, text, message):
    (tmp_path / "notes.json").write_text(text)
    with pytest.raises(ValueError, match=message):
        readResult(tmp_path / "notes.json", probes=fakeProbes())
