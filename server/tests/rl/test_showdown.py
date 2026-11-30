"""Leagues' deployment picks against each other (doc/rl-review.md R3)."""

import pytest

pytest.importorskip("torch")  # needs the train group

from rl.networks import NetworkSpec
from rl.side import Side
from training import showdown, train


def deployed(root, league: str, spec: NetworkSpec):
    for side in Side:
        spec.saveNew(root / league / f"{side.value}.pt", side, {"run": f"{league}-{side.value}"})


def test_every_jack_plays_every_police_and_the_table_is_saved(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(showdown, "DEPLOY", tmp_path / "deploy")
    monkeypatch.setattr(train, "TB_LOGS", tmp_path / "logs" / "tb")
    (tmp_path / "logs").mkdir()
    deployed(tmp_path / "deploy", "plain", NetworkSpec("gnn", hidden=8, layers=1))
    deployed(tmp_path / "deploy", "attn", NetworkSpec("gat", hidden=8, layers=1))
    showdown.main(["--leagues", "plain", "attn", "--games", "2"])
    table = (tmp_path / "logs" / "showdown-plain-attn.txt").read_text().splitlines()
    assert "plain police" in table[1] and "attn police" in table[1]
    rows = table[2:]
    assert [r.split()[0] for r in rows] == ["plain", "attn"] and all(r.count("±") == 2 for r in rows)


def test_a_league_without_picks_says_how_to_get_them(tmp_path, monkeypatch):
    monkeypatch.setattr(showdown, "DEPLOY", tmp_path / "deploy")
    with pytest.raises(SystemExit, match="make remote-best LEAGUE=nowhere"):
        showdown.main(["--leagues", "nowhere"])
