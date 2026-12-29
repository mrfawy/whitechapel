"""Every player and benchmark of a league on the one rating (league_ratings.py)."""

from thoth.core.testing.present import present
from thoth.train import paths
from thoth.train.league.benchmark_result import BenchmarkResult
from thoth.train.league.league_ratings import LeagueRatings, ratingText
from thoth.train.league.match_result import MatchResult
from thoth.train.league.models import PlayerKind
from thoth.train.league.registry import Registry
from toychase.toy_side import ToySide


def aLeague(tmp_path) -> Registry:
    """A runner bot that beats one chaser bot 80% and loses to the other 80%."""
    r = Registry(paths.registryPath(tmp_path))
    runner = r.population.add(ToySide.runner, PlayerKind.bot, "greedy")
    weak = r.population.add(ToySide.chaser, PlayerKind.bot, "random")
    strong = r.population.add(ToySide.chaser, PlayerKind.bot, "tracker")
    r.matches.add(MatchResult(runner.id, weak.id, games=100, firstWins=80, metricHits=0, seed=0))
    r.matches.add(MatchResult(runner.id, strong.id, games=100, firstWins=20, metricHits=0, seed=1))
    return r


def test_the_first_populations_first_player_is_pinned_at_zero(tmp_path):
    r = aLeague(tmp_path)
    [runner] = r.population.players(ToySide.runner)
    assert present(LeagueRatings.of(r, ToySide.runner).rating(runner)).value == 0.0


def test_a_player_that_wins_more_rates_higher_on_the_one_scale_of_both_sides(tmp_path):
    r = aLeague(tmp_path)
    ratings = LeagueRatings.of(r, ToySide.runner)
    weak, strong = r.population.players(ToySide.chaser)
    assert present(ratings.rating(weak)).value < 0.0 < present(ratings.rating(strong)).value


def test_a_benchmark_is_rated_with_the_players_it_met(tmp_path):
    r = aLeague(tmp_path)
    [runner] = r.population.players(ToySide.runner)
    r.benchmarks.add(BenchmarkResult(ToySide.chaser, "cheater", runner.id, games=100, wins=95.0, seed=2))
    ratings = LeagueRatings.of(r, ToySide.runner)
    strong = r.population.players(ToySide.chaser)[1]
    assert present(ratings.benchmark(ToySide.chaser, "cheater")).value > present(ratings.rating(strong)).value
    assert ratings.benchmark(ToySide.runner, "cheater") is None  # another side's benchmark of that name


def test_a_player_without_a_game_has_no_rating_and_reads_as_a_dash(tmp_path):
    r = aLeague(tmp_path)
    unplayed = r.population.add(ToySide.chaser, PlayerKind.bot, "evasive")
    rating = LeagueRatings.of(r, ToySide.runner).rating(unplayed)
    assert rating is None and ratingText(rating) == "-"
