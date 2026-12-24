"""Leagues' deployment picks against each other (train/showdown.py, doc/rl-review.md R3)."""

from pathlib import Path

import pytest

from whitechapel.agents.checkpoint import Checkpoint
from whitechapel.agents.networks import NetworkSpec
from whitechapel.toy.toy import GAME, GAME_OPTION
from whitechapel.toy.toy_side import ToySide
from whitechapel.train import paths, showdown
from whitechapel.train.evaluation import Evaluation
from whitechapel.train.showdown_config import ShowdownConfig
from whitechapel.train.train_result import TrainResult
from whitechapel.train.win_record import WinRecord


def deployed(root, league: str, spec: NetworkSpec):
    """A league's pick, where `make league-best` leaves it: <league>/deploy/<side>.pt."""
    for side in ToySide:
        Checkpoint.new(GAME, side, spec, {"run": f"{league}-{side.value}"}).save(
            root / league / "deploy" / f"{side.value}.pt"
        )


def test_every_runner_plays_every_chaser_through_the_trainer_and_the_table_is_saved(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(paths, "LEAGUES", tmp_path / "leagues")
    monkeypatch.setattr(paths, "SHOWDOWNS", tmp_path / "showdowns")
    monkeypatch.setattr(paths, "TB_LOGS", tmp_path / "tb")
    deployed(tmp_path / "leagues", "plain", NetworkSpec.of("gnn", hidden=8, layers=1))
    deployed(tmp_path / "leagues", "attn", NetworkSpec.of("gat", hidden=8, layers=1))
    showdown.main([*GAME_OPTION, "--leagues", "plain", "attn", "--games", "2", "--envs", "1"])
    table = (tmp_path / "showdowns" / "plain-attn" / "report.txt").read_text().splitlines()
    assert table[0].startswith("runner's win rate") and "rows: whose runner, columns: whose chaser" in table[0]
    assert "plain chaser" in table[1] and "attn chaser" in table[1]
    rows = table[2:4]
    assert [r.split()[0] for r in rows] == ["plain", "attn"] and all(r.count("±") == 2 for r in rows)
    assert table[5].startswith("runner: ") and table[6].startswith("chaser: ")  # each side's strongest pick
    runs = sorted(path.name for path in (tmp_path / "showdowns" / "plain-attn" / "runs").iterdir())
    assert [run.split("-runner-vs-")[0] for run in runs] == ["showdown-attn", "showdown-plain"]  # a run a row


class RecordedEvaluations:
    """Stands in for the trainer: records each row's run and returns one evaluation, the
    runner winning `wins` of 10 games against each chaser, by row."""

    def __init__(self, wins: dict[str, list[int]]):
        self.wins, self.runs = wins, []

    def __call__(self, request):
        self.runs.append(request.config)
        league = request.config.runLabel.removeprefix("showdown-")
        labels = [opponent.label for opponent in request.config.evaluated]
        records = {label: WinRecord(wins, 10) for label, wins in zip(labels, self.wins[league], strict=True)}
        return TrainResult(
            request.config.runLabel, Path("b.pt"), Path("l.pt"), 0.5, 0.1, 0.5, (Evaluation(0, records),)
        )


def test_a_row_is_an_evaluation_of_the_pick_against_every_column_on_the_same_seed(tmp_path, monkeypatch):
    monkeypatch.setattr(paths, "LEAGUES", tmp_path / "leagues")
    monkeypatch.setattr(paths, "SHOWDOWNS", tmp_path / "showdowns")
    for league in ("a", "b"):
        deployed(tmp_path / "leagues", league, NetworkSpec.of("gnn", hidden=8, layers=1))
    trainer = RecordedEvaluations({"a": [9, 6], "b": [1, 2]})
    report = showdown.showdown(GAME, ShowdownConfig(leagues=("a", "b"), games=10, seed=7), trainer)
    assert [run.start for run in trainer.runs] == [showdown.pick(league, ToySide.runner) for league in "ab"]
    for run in trainer.runs:
        assert run.schedule.budget == 0 and run.seed == 7 and run.evalGames == 20 and run.episode == "full"
        assert [o.spec for o in run.evaluated] == [showdown.pick(league, ToySide.chaser) for league in "ab"]
        assert {o.weight for o in run.evaluated} == {1.0}
    assert "90% ±" in report.splitlines()[2] and "20% ±" in report.splitlines()[3]
    assert "runner: a's pick the strongest on average (75%" in report and "clearly the strongest" in report
    assert "chaser: b's pick the strongest on average" in report and "level with a" in report


def test_a_league_without_picks_says_how_to_get_them(tmp_path, monkeypatch):
    monkeypatch.setattr(paths, "LEAGUES", tmp_path / "leagues")
    with pytest.raises(SystemExit, match="make remote-best .* league nowhere"):
        showdown.main([*GAME_OPTION, "--leagues", "nowhere"])


def test_a_showdown_needs_leagues():
    with pytest.raises(SystemExit):
        showdown.parseArgs(GAME_OPTION)
    args = showdown.parseArgs([*GAME_OPTION, "--leagues", "a", "b"])
    assert args.leagues == ["a", "b"] and args.games > 0
