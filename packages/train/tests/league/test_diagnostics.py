"""Every finished run of a league, diagnosed (train/league/diagnostics.py)."""

from packages.train.tests.league.helpers import GAME, networkVsBots, newLeague
from whitechapel.core.testing.present import present
from whitechapel.toy.toy import CHASERS, GAME_OPTION
from whitechapel.train import paths
from whitechapel.train.diagnostics.run_verdict import RunVerdict
from whitechapel.train.league import __main__ as cli
from whitechapel.train.league.diagnostics import DIAGNOSIS, diagnose, runsReport


def test_every_finished_run_is_diagnosed_once_and_reported_by_generation(tmp_path):
    lg = newLeague(tmp_path, score=networkVsBots)
    lg.run(generations=1)
    finished = [r for r in lg.registry.generations.responses() if r.path is not None]
    diagnoses = diagnose(GAME, lg.registry, workers=1, games=2)
    assert [d.run for d in diagnoses] == [r.run for r in finished] and len(diagnoses) == 6  # 3 roles, 2 populations
    # the fake trainer's network is a copy of its start: nothing moved
    assert all(d.probe.changed == 0.0 and d.generation == 1 for d in diagnoses)
    kept = [tmp_path / "league" / "runs" / (r.run or "") / DIAGNOSIS for r in finished]
    assert all(path.exists() for path in kept)
    modified = [path.stat().st_mtime_ns for path in kept]
    assert diagnose(GAME, lg.registry, workers=1, games=2) == diagnoses  # read back, not made again
    assert [path.stat().st_mtime_ns for path in kept] == modified
    for diagnosis, response in zip(diagnoses, finished, strict=True):  # each with its run's verdict
        assert diagnosis.verdict == RunVerdict(
            present(response.startRate),
            present(response.endRate),
            present(response.noise),
            present(response.result).value,
            present(response.verdictGames),
        )
    report = runsReport(diagnoses)
    assert "generation 1" in report and report.count(f"{CHASERS.name} ") >= 3 and "moved 0%" in report
    assert all(f"verdict {d.verdict.line()} |" in report for d in diagnoses)


def test_the_command_writes_the_runs_table_to_the_report(tmp_path, monkeypatch):
    monkeypatch.setattr(paths, "LEAGUES", tmp_path / "leagues")
    lg = newLeague(tmp_path, name="diag", location=tmp_path / "leagues" / "diag", score=networkVsBots, envs=1)
    lg.run(generations=1)
    lg.registry.close()
    cli.main([*GAME_OPTION, "--name", "diag", "--envs", "1", "--diagnose"])
    assert "generation 1" in (tmp_path / "leagues" / "diag" / "report" / "runs.txt").read_text()
