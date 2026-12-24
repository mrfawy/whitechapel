"""Every finished run of a league, diagnosed (train/league/diagnostics.py):
its curves, and the probes on its last evaluation's trace."""

from itertools import product

from packages.train.tests.league.fakes import TracedTrainer
from packages.train.tests.league.helpers import networkVsBots, newLeague
from whitechapel.telemetry.result_files import resultPath
from whitechapel.toy.toy import GAME_OPTION
from whitechapel.toy.toy_side import ToySide
from whitechapel.train import paths
from whitechapel.train.league import __main__ as cli
from whitechapel.train.league.diagnostics import DIAGNOSIS_PROBES, NO_EVALUATION, diagnose, runsReport


def test_every_finished_run_is_probed_once_on_its_last_evaluation_and_reported_by_generation(tmp_path):
    lg = newLeague(tmp_path, score=networkVsBots, trainer=TracedTrainer(tmp_path / "runs"))
    lg.run(generations=1)
    finished = [r for r in lg.registry.generations.responses() if r.path is not None]
    diagnoses = diagnose(lg.registry, workers=1)
    assert [d.run for d in diagnoses] == [r.run for r in finished] and len(diagnoses) == 6  # 3 roles, 2 sides
    assert all(set(d.answers.results) == set(DIAGNOSIS_PROBES) and d.generation == 1 for d in diagnoses)
    # the fake trainer's network is a copy of its start: nothing moved
    assert all(d.answers.results["moved"].numbers()["changed"] == 0.0 for d in diagnoses)
    traces = [d.trace for d in diagnoses if d.trace is not None]
    kept = [resultPath(trace, probe) for trace, probe in product(traces, DIAGNOSIS_PROBES)]
    assert len(kept) == 24 and all(path.exists() for path in kept)  # beside each run's traces/eval-0
    modified = [path.stat().st_mtime_ns for path in kept]
    again = diagnose(lg.registry, workers=1)
    assert [d.answers for d in again] == [d.answers for d in diagnoses]  # read back, not measured again
    assert [path.stat().st_mtime_ns for path in kept] == modified
    report = runsReport(diagnoses)
    assert "generation 1" in report and report.count(f"{ToySide.chaser.value} ") >= 3 and "moved 0%" in report
    assert "per game move" in report and "critic explains" in report


def test_a_run_that_recorded_no_evaluation_is_reported_without_its_probes(tmp_path):
    lg = newLeague(tmp_path, score=networkVsBots)  # the plain fake trainer: a copy, no run's record
    lg.run(generations=1)
    diagnoses = diagnose(lg.registry, workers=1)
    assert all(d.trace is None and d.answers.results == {} for d in diagnoses)
    assert all(set(d.answers.refusals.values()) == {NO_EVALUATION} for d in diagnoses)
    assert f"not probed ({', '.join(DIAGNOSIS_PROBES)}): {NO_EVALUATION}" in runsReport(diagnoses)


def test_the_command_writes_the_runs_table_to_the_report(tmp_path, monkeypatch):
    monkeypatch.setattr(paths, "LEAGUES", tmp_path / "leagues")
    location = tmp_path / "leagues" / "diag"
    lg = newLeague(tmp_path, name="diag", location=location, score=networkVsBots, envs=1)
    lg.run(generations=1)
    lg.registry.close()
    cli.main([*GAME_OPTION, "--name", "diag", "--envs", "1", "--diagnose"])
    assert "generation 1" in (tmp_path / "leagues" / "diag" / "report" / "runs.txt").read_text()
