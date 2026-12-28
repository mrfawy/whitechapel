"""The standings (make league-status)."""

from packages.train.tests.league.helpers import (
    GAME,
    addChampion,
    byStrength,
    laterChampionsAreStronger,
    newLeague,
    saveCheckpoint,
    standingsRows,
)
from thoth.core.testing.present import present
from thoth.train import paths
from thoth.train.league.hardest_to_beat import worstCase
from thoth.train.league.league_ratings import LeagueRatings, ratingText
from thoth.train.league.match_result import MatchResult
from thoth.train.league.match_totals import MatchTotals
from thoth.train.league.models import PlayerKind
from thoth.train.league.registry import Registry
from thoth.train.league.standings import standings
from toychase.toy_side import ToySide


def worstText(totals: MatchTotals, player, minGames: int) -> str:
    score = worstCase(totals, player, minGames)
    return f"{score.worstCase:.0%}" if score is not None else "-"


def test_standings_list_each_side_best_rated_first_with_worst_case_role_and_path(tmp_path):
    runnerImport = saveCheckpoint(tmp_path / "seeds" / "runner-seed.pt", ToySide.runner)
    lg = newLeague(tmp_path, score=byStrength(laterChampionsAreStronger), imports=[str(runnerImport)])
    minGames = lg.config.worstCaseGames
    lg.bootstrap()
    assert standings(lg.registry, GAME.sides, minGames).splitlines()[-1] == "0 generations, 9 matches"
    lg.run(generations=1)
    r = lg.registry
    text = standings(r, GAME.sides, minGames)
    totals = MatchTotals(r.matches.all())
    ratings = LeagueRatings.of(r, ToySide.runner)
    assert text.splitlines()[0] == "runner:   rating   worst  role"
    for side in ToySide:
        ranked = sorted(r.population.players(side), key=lambda p: (-present(ratings.rating(p)).value, p.id))
        rows = standingsRows(text, side)
        assert len(rows) == len(ranked)
        for player, row in zip(ranked, rows, strict=False):
            role = player.role.tag if player.role else player.kind.value
            fields = [ratingText(ratings.rating(player)), worstText(totals, player, minGames), role, player.name]
            assert row == fields + ([player.path] if player.kind == PlayerKind.network else [])
    # the main exploiter hasn't exploited the main in one run, so only the league exploiter joined
    assert {row[2] for row in standingsRows(text, ToySide.runner)} == {"bot", "network", "main", "league_exploiter"}
    assert text.splitlines()[-1] == f"1 generations, {r.matches.count()} matches"


def test_a_worst_case_counts_only_the_opponents_of_enough_games(tmp_path):
    r = Registry(paths.registryPath(tmp_path))
    runner = r.population.add(ToySide.runner, PlayerKind.bot, "greedy")
    chaser = r.population.add(ToySide.chaser, PlayerKind.bot, "random")
    r.matches.add(MatchResult(runner.id, chaser.id, games=10, firstWins=7, metricHits=1, seed=0))
    assert [row[1] for row in standingsRows(standings(r, GAME.sides, 10), ToySide.runner)] == ["70%"]
    assert [row[1] for row in standingsRows(standings(r, GAME.sides, 10), ToySide.chaser)] == ["30%"]
    assert [row[1] for row in standingsRows(standings(r, GAME.sides, 11), ToySide.runner)] == ["-"]
    addChampion(r, ToySide.chaser, "chaser-main-1")  # joined, hasn't played yet: the runner's worst case stands
    text = standings(r, GAME.sides, 10)
    assert [row[1:3] for row in standingsRows(text, ToySide.runner)] == [["70%", "bot"]]
    rated = ratingText(LeagueRatings.of(r, ToySide.runner).rating(chaser))
    assert [row[:4] for row in standingsRows(text, ToySide.chaser)] == [
        [rated, "30%", "bot", "random"],
        ["-", "-", "main", "chaser-main-1"],  # unrated before its first game: last
    ]
