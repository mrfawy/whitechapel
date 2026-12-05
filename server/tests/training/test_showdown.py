"""Leagues' deployment picks against each other (training/showdown.py, doc/rl-review.md R3)."""

import pytest

pytest.importorskip("torch")  # needs the train group

from agents.checkpoint import Checkpoint
from agents.networks import NetworkKind, NetworkSpec
from tests.toy.toy import GAME, GAME_OPTION
from tests.toy.toy_side import ToySide
from training import paths, showdown


def deployed(root, league: str, spec: NetworkSpec):
    """A league's pick, where `make league-best` leaves it: <league>/deploy/<side>.pt."""
    for side in ToySide:
        Checkpoint.new(GAME, side, spec, {"run": f"{league}-{side.value}"}).save(
            root / league / "deploy" / f"{side.value}.pt"
        )


def test_every_runner_plays_every_chaser_and_the_table_is_saved(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(paths, "LEAGUES", tmp_path / "leagues")
    monkeypatch.setattr(paths, "LOGS", tmp_path / "logs")
    (tmp_path / "logs").mkdir()
    deployed(tmp_path / "leagues", "plain", NetworkSpec(NetworkKind.gnn, hidden=8, layers=1))
    deployed(tmp_path / "leagues", "attn", NetworkSpec(NetworkKind.gat, hidden=8, layers=1))
    showdown.main([*GAME_OPTION, "--leagues", "plain", "attn", "--games", "2"])
    table = (tmp_path / "logs" / "showdown-plain-attn.txt").read_text().splitlines()
    assert table[0].startswith("runner's win rate") and "rows: whose runner, columns: whose chaser" in table[0]
    assert "plain chaser" in table[1] and "attn chaser" in table[1]
    rows = table[2:]
    assert [r.split()[0] for r in rows] == ["plain", "attn"] and all(r.count("±") == 2 for r in rows)


def test_a_league_without_picks_says_how_to_get_them(tmp_path, monkeypatch):
    monkeypatch.setattr(paths, "LEAGUES", tmp_path / "leagues")
    with pytest.raises(SystemExit, match="make remote-best .* league nowhere"):
        showdown.main([*GAME_OPTION, "--leagues", "nowhere"])


def test_a_showdown_needs_leagues():
    with pytest.raises(SystemExit):
        showdown.parseArgs(GAME_OPTION)
    args = showdown.parseArgs([*GAME_OPTION, "--leagues", "a", "b"])
    assert args.leagues == ["a", "b"] and args.games > 0
