"""Leagues' deployment picks against each other (train/showdown.py, doc/rl-review.md R3)."""

import pytest

from whitechapel.agents.checkpoint import Checkpoint
from whitechapel.agents.networks import NetworkSpec
from whitechapel.core.game import Game
from whitechapel.core.population import populationsOf
from whitechapel.toy.toy import CONNECT_FOUR, CONNECT_FOUR_OPTION, GAME, GAME_OPTION, PLAYERS
from whitechapel.train import paths, showdown


def deployed(root, league: str, spec: NetworkSpec, game: Game = GAME):
    """A league's picks, where `make league-best` leaves them: <league>/deploy/<population>.pt."""
    for players in populationsOf(game):
        Checkpoint.new(game, players, spec, {"run": f"{league}-{players.name}"}).save(
            root / league / "deploy" / f"{players.name}.pt"
        )


def test_every_runner_pick_plays_every_chaser_pick_and_the_table_is_saved(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(paths, "LEAGUES", tmp_path / "leagues")
    monkeypatch.setattr(paths, "LOGS", tmp_path / "logs")
    (tmp_path / "logs").mkdir()
    deployed(tmp_path / "leagues", "plain", NetworkSpec.of("gnn", hidden=8, layers=1))
    deployed(tmp_path / "leagues", "attn", NetworkSpec.of("gat", hidden=8, layers=1))
    showdown.main([*GAME_OPTION, "--leagues", "plain", "attn", "--games", "2"])
    table = (tmp_path / "logs" / "showdown-plain-attn.txt").read_text().splitlines()
    assert table[0].startswith("the row pick's win rate")
    assert "rows: whose player.runner, columns: whose player.chaser" in table[0]
    assert "plain player.chaser" in table[1] and "attn player.chaser" in table[1]
    rows = table[2:]
    assert [r.split()[0] for r in rows] == ["plain", "attn"] and all(r.count("±") == 2 for r in rows)


def test_a_symmetric_games_picks_play_each_other_and_the_table_is_saved(tmp_path, monkeypatch):
    monkeypatch.setattr(paths, "LEAGUES", tmp_path / "leagues")
    monkeypatch.setattr(paths, "LOGS", tmp_path / "logs")
    (tmp_path / "logs").mkdir()
    for league in ("plain", "attn"):  # one pick each: deploy/player.pt
        deployed(tmp_path / "leagues", league, NetworkSpec.of("gnn", hidden=8, layers=1), CONNECT_FOUR)
    showdown.main([*CONNECT_FOUR_OPTION, "--leagues", "plain", "attn", "--games", "2"])
    table = (tmp_path / "logs" / "showdown-plain-attn.txt").read_text().splitlines()
    assert "rows: whose player, columns: whose player" in table[0]
    assert "plain player" in table[1] and "attn player" in table[1]
    assert [r.split()[0] for r in table[2:]] == ["plain", "attn"]


def test_a_league_without_picks_says_how_to_get_them(tmp_path, monkeypatch):
    monkeypatch.setattr(paths, "LEAGUES", tmp_path / "leagues")
    with pytest.raises(SystemExit, match="make remote-best .* league nowhere"):
        showdown.main([*GAME_OPTION, "--leagues", "nowhere"])


def test_a_showdown_needs_leagues():
    with pytest.raises(SystemExit):
        showdown.parseArgs(GAME_OPTION)
    args = showdown.parseArgs([*GAME_OPTION, "--leagues", "a", "b"])
    assert args.leagues == ["a", "b"] and args.games > 0


def test_a_symmetric_games_pair_plays_from_both_seats_on_the_same_games():
    mine = showdown.pairRecord(CONNECT_FOUR, PLAYERS, ("random", "greedy"), 6, 5)
    theirs = showdown.pairRecord(CONNECT_FOUR, PLAYERS, ("greedy", "random"), 6, 5)
    assert mine.games == theirs.games == 6  # three from each seat
    assert mine.wins + theirs.wins == pytest.approx(6)  # the same games, seen from each pick
    assert showdown.pairRecord(CONNECT_FOUR, PLAYERS, ("random", "random"), 6, 5).wins == pytest.approx(3)
