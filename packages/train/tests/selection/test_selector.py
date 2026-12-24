"""A selection (train/selection/selector.py): one candidate per value of a run
config's setting, a trial each through the trainer, resumable, each judged
against the baseline beyond noise. Most tests run the gae-lambda kind made in
the tests (helpers.py), so what they pin is the base's, whatever the kind."""

from dataclasses import replace
from pathlib import Path

import pytest

from packages.train.tests.selection.helpers import LAMBDAS, SHAPERS, SHARED, FakeTrainer, evaluations, loaded
from whitechapel.toy.toy import GAME_OPTION
from whitechapel.toy.toy_side import ToySide
from whitechapel.train.selection.__main__ import main
from whitechapel.train.selection.candidate_result import CandidateResult


def lambdas(tmp_path: Path, *flags: str, trainer=None):
    return loaded(tmp_path, LAMBDAS + SHARED, *flags, trainer=trainer or FakeTrainer())


def test_a_kind_made_outside_the_base_runs_through_it_unchanged(tmp_path):
    trainer = FakeTrainer()
    report = lambdas(tmp_path, trainer=trainer).run()
    assert [request.config.ppo.gaeLambda for request in trainer.calls] == [0.9, 0.95, 0.97, 0.99]
    assert [request.config.runLabel for request in trainer.calls] == [
        "lambdas-lambda-0.9",
        "lambdas-lambda-0.95",
        "lambdas-lambda-0.97",
        "lambdas-lambda-0.99",
    ]
    baseline = trainer.calls[0].config
    for request in trainer.calls:  # the same run, its seed too, but for its value and its label
        assert replace(request.config, ppo=baseline.ppo, runLabel=baseline.runLabel) == baseline
    assert baseline.side == ToySide.runner and baseline.schedule.budget == 2000
    assert "gae-lambda selection lambdas: which [runner.ppo] gae-lambda teaches runner best" in report


def test_the_selectors_keys_are_checked_at_load(tmp_path):
    with pytest.raises(ValueError, match="tries 2 values or more, not 1"):
        lambdas(tmp_path, "--values", "0.9")
    with pytest.raises(ValueError, match="the baseline, 'lambda-0.8', is one of the values: lambda-0.9, lambda-0.95"):
        lambdas(tmp_path, "--baseline", "lambda-0.8")
    with pytest.raises(ValueError, match="each value once: lambda-0.9, lambda-0.9"):
        lambdas(tmp_path, "--values", "0.9", "0.90")
    with pytest.raises(ValueError, match="needs a name"):
        lambdas(tmp_path, "--name", "")


def test_the_shared_run_is_a_ppo_run_that_leaves_the_varied_key_to_the_candidates(tmp_path):
    with pytest.raises(ValueError, match="a selection's trials are ppo runs, not imitate runs"):
        lambdas(tmp_path, "--objective", "imitate", "--runner-imitate-teacher", "greedy")
    with pytest.raises(ValueError, match="labels its runs by its name and their value"):
        lambdas(tmp_path, "--run-label", "mine")
    with pytest.raises(ValueError, match=r"sets \[runner.ppo\] gae-lambda for each candidate"):
        lambdas(tmp_path, "--runner-ppo-gae-lambda", "0.5")


def test_a_stopped_selection_resumes_without_running_a_finished_candidate_again(tmp_path):
    with pytest.raises(RuntimeError, match="went down"):
        lambdas(tmp_path, "--seed", "7", trainer=FakeTrainer(failAfter=1)).run()
    resumed = FakeTrainer()
    report = lambdas(tmp_path, "--seed", "8", trainer=resumed).run()  # a config without a seed draws anew
    assert [request.config.runLabel for request in resumed.calls] == [
        "lambdas-lambda-0.95",
        "lambdas-lambda-0.97",
        "lambdas-lambda-0.99",
    ]
    assert {request.config.seed for request in resumed.calls} == {7}  # the seed the selection started with
    assert "not run yet" not in report and (tmp_path / "lambdas" / "curves.png").exists()
    again = FakeTrainer()
    lambdas(tmp_path, trainer=again).run()
    assert again.calls == []


def test_other_values_or_another_kind_under_the_same_name_are_refused(tmp_path):
    lambdas(tmp_path).run()
    with pytest.raises(ValueError, match="a gae-lambda selection of lambda-0.9, .*: other values need a new name"):
        lambdas(tmp_path, "--values", "0.9", "0.95").run()
    with pytest.raises(ValueError, match="other values need a new name"):
        loaded(tmp_path, SHAPERS, "--name", "lambdas", trainer=FakeTrainer()).run()


def reportOf(tmp_path: Path, finals: dict[str, int]) -> str:
    """The report of the lambdas selection (baseline lambda-0.9) with these final wins of 400 games."""
    selection = lambdas(tmp_path)
    for label, wins in finals.items():
        played = evaluations(160, wins, games=400)
        record = CandidateResult(label, f"run-{label}", "last.pt", "budget spent", 3.0, played)
        record.save(selection.resultPath(label))
    return selection.writeReport()


def test_the_report_gives_each_candidate_its_curve_and_a_verdict_beyond_noise(tmp_path):
    # 400 games at 50%: the difference's noise is about 7 points
    report = reportOf(tmp_path, {"lambda-0.9": 200, "lambda-0.95": 260, "lambda-0.97": 208, "lambda-0.99": 140})
    lines = report.splitlines()
    assert any(line.startswith("lambda-0.9 (the baseline): run run-lambda-0.9") for line in lines)
    assert "  final 50% ± 5%" in lines
    assert any("over the baseline +15 ± 7 points: better" in line for line in lines)
    assert any("over the baseline +2 ± 7 points: level" in line for line in lines)
    assert any("over the baseline -15 ± 7 points: worse" in line for line in lines)
    header = next(line for line in lines if "decisions" in line and "total" in line)
    assert header.split() == ["decisions", "total", "greedy"]
    assert any(line.split()[:3] == ["1,000", "65%", "±"] for line in lines)  # lambda-0.95's last evaluation


def test_the_choice_is_the_best_final_rate_among_those_better_than_the_baseline(tmp_path):
    report = reportOf(tmp_path, {"lambda-0.9": 200, "lambda-0.95": 260, "lambda-0.97": 290, "lambda-0.99": 140})
    assert (
        "selection: lambda-0.97, the highest final rate (72%) of those better than the baseline "
        "(lambda-0.95, lambda-0.97)"
    ) in report


def test_none_beats_the_baseline_or_the_choice_waits(tmp_path):
    level = {"lambda-0.9": 200, "lambda-0.95": 205, "lambda-0.97": 190, "lambda-0.99": 100}
    assert "selection: none beats the baseline (lambda-0.9)" in reportOf(tmp_path / "1", level)
    waiting = reportOf(tmp_path / "2", {"lambda-0.95": 260})
    assert "selection: waiting for lambda-0.9, lambda-0.97, lambda-0.99" in waiting
    assert "lambda-0.97: not run yet" in waiting and "its gain over the baseline once the baseline has run" in waiting


def test_the_command_prints_the_report_without_running(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr("whitechapel.train.paths.SELECTIONS", tmp_path)
    config = tmp_path / "shapers.toml"
    config.write_text(SHAPERS)
    main([*GAME_OPTION, "--config", str(config), "--report"])
    assert "selection: waiting for none, home" in capsys.readouterr().out
    assert (tmp_path / "runner-shapers" / "report.txt").exists()


def test_an_unknown_kind_in_the_config_ends_the_command_with_a_message(tmp_path):
    config = tmp_path / "nope.toml"
    config.write_text(SHAPERS.replace('selector = "shaper"', 'selector = "nope"'))
    with pytest.raises(SystemExit, match="no selector 'nope'"):
        main([*GAME_OPTION, "--config", str(config), "--report"])
