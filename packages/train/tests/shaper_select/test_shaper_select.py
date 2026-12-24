"""A shaper selection (train/shaper_select/): one trainer run per shaper, the
same run but for its shaper and label, measured against the baseline beyond noise."""

from dataclasses import replace
from pathlib import Path

import pytest

from whitechapel.toy.toy import GAME, GAME_OPTION
from whitechapel.toy.toy_rewards import ToyRewards
from whitechapel.toy.toy_side import ToySide
from whitechapel.train.evaluation import Evaluation
from whitechapel.train.shaper_select.__main__ import configOf, main, parseArgs
from whitechapel.train.shaper_select.candidate_result import CandidateResult
from whitechapel.train.shaper_select.shaper_select import ShaperSelect
from whitechapel.train.shaper_select.shaper_select_config import ShaperSelectConfig
from whitechapel.train.train_config import TrainConfig
from whitechapel.train.train_result import TrainResult
from whitechapel.train.win_record import WinRecord

SELECTION = (
    'name = "runner-shapers"\nshapers = ["none", "home"]\nbaseline = "none"\n'
    'side = "runner"\nopponent = "greedy"\neval-opponents = ["greedy", "random"]\neval-games = 40\nenvs = 1\n'
    "[runner.ppo]\nbudget = 2000\neval-every = 1000\ngae-lambda = 0.9\n[runner.rewards]\ngamma = 0.9\n"
)


def selectionFile(tmp_path: Path, text: str = SELECTION) -> Path:
    path = tmp_path / "shaper_select.toml"
    path.write_text(text)
    return path


def loaded(tmp_path: Path, *flags: str) -> ShaperSelectConfig:
    return configOf(GAME, parseArgs(GAME, [*GAME_OPTION, "--config", str(selectionFile(tmp_path)), *flags]))


def evaluations(*wins: int, games: int = 100) -> tuple[Evaluation, ...]:
    """One evaluation per value, 50,000 decisions apart, `wins` of `games` against one opponent."""
    return tuple(Evaluation(50_000 * k, {"greedy": WinRecord(w, games)}) for k, w in enumerate(wins))


class FakeTrainer:
    """Records each run and returns its evaluations: the runner wins `rates[shaper]` of
    100 games at the end; `failAfter` runs, the machine goes down."""

    def __init__(self, rates: dict[str, int], failAfter: int | None = None):
        self.rates, self.failAfter, self.calls = rates, failAfter, []

    def __call__(self, request):
        if self.failAfter is not None and len(self.calls) >= self.failAfter:
            raise RuntimeError("the machine went down")
        self.calls.append(request)
        shaper = request.config.rewards.shaper(request.config.side)
        last = request.checkpoints / request.config.runLabel / "last.pt"
        return TrainResult(
            request.config.runLabel,
            last,
            last,
            0.5,
            0.1,
            0.5,
            evaluations(40, self.rates[shaper]),
            60.0,
            "budget spent",
        )


def test_a_selection_config_is_a_run_config_and_the_selectors_keys(tmp_path):
    config = loaded(tmp_path)
    assert (config.name, config.shapers, config.baseline, config.parallel) == (
        "runner-shapers",
        ("none", "home"),
        "none",
        1,
    )
    assert config.run.side == ToySide.runner and config.run.schedule.budget == 2000 and config.run.ppo.gaeLambda == 0.9
    assert config.rewards == {
        "none": ToyRewards(gammaRunner=0.9),
        "home": ToyRewards(runnerShaper="home", gammaRunner=0.9),
    }  # the game's for the side, with the file's reward keys and the shaper


def test_the_selection_runs_one_run_per_shaper_differing_only_in_its_shaper_and_label(tmp_path):
    trainer = FakeTrainer({"none": 50, "home": 70})
    ShaperSelect(loaded(tmp_path), GAME, trainer, root=tmp_path).run()
    runs = {request.config.rewards.shaper(ToySide.runner): request.config for request in trainer.calls}
    assert set(runs) == {"none", "home"}
    assert {shaper: run.runLabel for shaper, run in runs.items()} == {
        "none": "runner-shapers-none",
        "home": "runner-shapers-home",
    }
    baseline = runs["none"]
    assert replace(runs["home"], rewards=baseline.rewards, runLabel=baseline.runLabel) == baseline  # the seed too
    assert all(request.checkpoints == tmp_path / "runner-shapers" / "runs" for request in trainer.calls)


def test_a_shaper_the_side_has_none_of_or_a_shaper_in_the_file_is_refused_at_load(tmp_path):
    with pytest.raises(ValueError, match="the runner has no shaper 'pursuit'"):
        loaded(tmp_path, "--shapers", "none", "pursuit")  # the chaser's
    with pytest.raises(ValueError, match=r"sets \[runner.rewards\] shaper for each candidate"):
        loaded(tmp_path, "--runner-rewards-shaper", "home")
    with pytest.raises(ValueError, match="the baseline, .pursuit., is one of the shapers: none, home"):
        loaded(tmp_path, "--baseline", "pursuit")


def test_a_stopped_selection_resumes_without_running_a_finished_candidate_again(tmp_path):
    config = loaded(tmp_path)
    with pytest.raises(RuntimeError, match="went down"):
        ShaperSelect(config, GAME, FakeTrainer({"none": 50, "home": 70}, failAfter=1), root=tmp_path).run()
    resumed = FakeTrainer({"none": 50, "home": 70})
    fresh = replace(config, run=replace(config.run, seed=config.run.seed + 1))  # a run config without a seed draws anew
    report = ShaperSelect(fresh, GAME, resumed, root=tmp_path).run()
    assert [request.config.runLabel for request in resumed.calls] == ["runner-shapers-home"]
    assert resumed.calls[0].config.seed == config.run.seed  # the seed the selection started with
    assert "not run yet" not in report and (tmp_path / "runner-shapers" / "curves.png").exists()


def test_other_shapers_need_a_new_name(tmp_path):
    ShaperSelect(loaded(tmp_path), GAME, FakeTrainer({"none": 50, "home": 70}), root=tmp_path).run()
    other = replace(loaded(tmp_path), shapers=("home", "none"))
    with pytest.raises(ValueError, match="other shapers need a new name"):
        ShaperSelect(other, GAME, FakeTrainer({}), root=tmp_path).run()


def threeWay(tmp_path: Path, finals: dict[str, int]) -> str:
    """The report of a selection of shapers a, b, c, d (baseline a) with these final wins of 400 games."""
    run = TrainConfig(side=ToySide.runner, seed=1)
    shapers = ("a", "b", "c", "d")
    config = ShaperSelectConfig(run, {s: ToyRewards() for s in shapers}, name="s", shapers=shapers, baseline="a")
    selection = ShaperSelect(config, GAME, FakeTrainer({}), root=tmp_path)
    for shaper, wins in finals.items():
        played = evaluations(160, wins, games=400)
        CandidateResult(shaper, f"run-{shaper}", "last.pt", "budget spent", 3.0, played).save(
            selection.resultPath(shaper)
        )
    return selection.writeReport()


def test_the_report_gives_each_candidate_its_curve_and_a_verdict_beyond_noise(tmp_path):
    # 400 games at 50%: the difference's noise is about 7 points
    report = threeWay(tmp_path, {"a": 200, "b": 260, "c": 208, "d": 140})
    lines = report.splitlines()
    assert any(line.startswith("a (the baseline): run run-a") for line in lines)
    assert "  final 50% ± 5%" in lines
    assert any("over the baseline +15 ± 7 points: better" in line for line in lines)
    assert any("over the baseline +2 ± 7 points: level" in line for line in lines)
    assert any("over the baseline -15 ± 7 points: worse" in line for line in lines)
    header = next(line for line in lines if "decisions" in line and "total" in line)
    assert header.split() == ["decisions", "total", "greedy"]
    assert any(line.split()[:3] == ["50,000", "65%", "±"] for line in lines)  # b's last evaluation


def test_the_selection_is_the_best_final_rate_among_those_better_than_the_baseline(tmp_path):
    report = threeWay(tmp_path, {"a": 200, "b": 260, "c": 290, "d": 140})
    assert "selection: c, the highest final rate (72%) of those better than the baseline (b, c)" in report


def test_none_beats_the_baseline_or_the_selection_waits(tmp_path):
    assert "selection: none beats the baseline (a)" in threeWay(
        tmp_path / "1", {"a": 200, "b": 205, "c": 190, "d": 100}
    )
    waiting = threeWay(tmp_path / "2", {"b": 260})
    assert "selection: waiting for a, c, d" in waiting and "c: not run yet" in waiting
    assert "its gain over the baseline once the baseline has run" in waiting


def test_the_command_prints_the_report_without_running(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr("whitechapel.train.paths.SHAPER_SELECTIONS", tmp_path)
    main([*GAME_OPTION, "--config", str(selectionFile(tmp_path)), "--report"])
    assert "selection: waiting for none, home" in capsys.readouterr().out
    assert (tmp_path / "runner-shapers" / "report.txt").exists()
