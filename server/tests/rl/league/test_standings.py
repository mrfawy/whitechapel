"""The standings (make league-status)."""

import pytest

pytest.importorskip("tianshou")  # needs the train group

from rl.side import Side
from tests.rl.league.helpers import (
    GAME,
    addChampion,
    byStrength,
    laterChampionsAreStronger,
    newLeague,
    saveCheckpoint,
    standingsRows,
)
from training import paths
from training.league.meta_game import MetaGame
from training.league.models import PlayerKind
from training.league.registry import Registry
from training.league.standings import standings


def test_standings_list_each_side_best_first_with_worst_case_role_and_path(tmp_path):
    jackImport = saveCheckpoint(tmp_path / "seeds" / "jack-seed.pt", Side.jack)
    lg = newLeague(tmp_path, score=byStrength(laterChampionsAreStronger), imports=[str(jackImport)])
    lg.bootstrap()
    assert standings(lg.registry, GAME.sides).splitlines()[-1] == "0 generations, 10 matches"
    lg.run(generations=1)
    r = lg.registry
    text = standings(r, GAME.sides)
    table = MetaGame.of(r.players(Side.jack), r.players(Side.police), r.matches())
    assert text.splitlines()[0] == "jack:   rating  weight   worst  role"
    for side in Side:
        ranked = sorted(r.players(side), key=lambda p: (-p.rating, p.id))
        rows = standingsRows(text, side)
        assert len(rows) == len(ranked)
        for player, row in zip(ranked, rows, strict=False):
            role = player.role.tag if player.role else player.kind.value
            fields = [
                f"{player.rating:.0%}",
                f"{player.weight:.0%}",
                f"{table.worstCase(player):.0%}",
                role,
                player.name,
            ]
            assert row == fields + ([player.path] if player.kind == PlayerKind.network else [])
    # the main exploiter hasn't exploited the main in one run, so only the league exploiter joined
    assert {row[3] for row in standingsRows(text, Side.jack)} == {"bot", "network", "main", "league_exploiter"}
    value = r.generations()[0].value
    assert text.splitlines()[-1] == f"1 generations, jack's equilibrium win rate {value:.0%}, {r.matchCount()} matches"


def test_standings_show_no_worst_case_while_some_pairs_havent_played(tmp_path):
    r = Registry(paths.registryPath(tmp_path))
    jack = r.addPlayer(Side.jack, PlayerKind.bot, "evasive")
    police = r.addPlayer(Side.police, PlayerKind.bot, "random")
    r.addMatch(jack.id, police.id, games=10, firstWins=7, metricHits=1, seed=0)
    assert [row[2] for row in standingsRows(standings(r, GAME.sides), Side.jack)] == ["70%"]
    assert [row[2] for row in standingsRows(standings(r, GAME.sides), Side.police)] == ["30%"]
    addChampion(r, Side.police, "police-main-1")  # joined, hasn't played yet
    text = standings(r, GAME.sides)
    assert [row[2:4] for row in standingsRows(text, Side.jack)] == [["-", "bot"]]
    assert sorted(row[2:5] for row in standingsRows(text, Side.police)) == [
        ["-", "bot", "random"],
        ["-", "main", "police-main-1"],
    ]
