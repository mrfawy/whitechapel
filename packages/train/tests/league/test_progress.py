"""The league's progress plots and the data behind them (progress.py, progress_plots.py)."""

import pytest

from packages.train.tests.league.helpers import (
    GAME,
    POOLS,
    byStrength,
    generationOf,
    isNetwork,
    laterChampionsAreStronger,
    networks,
    networkVsBots,
    newLeague,
    penniesScore,
    saveCheckpoint,
    tensorBoardEvents,
)
from thoth.core.testing.present import present
from thoth.train.league.league_ratings import LeagueRatings, ratingText
from thoth.train.league.models import Role
from thoth.train.league.progress import benchmarkRating, pool, poolBest, ratingPoints, strengthPoints, summary
from thoth.train.league.progress_plots import progressFigures, writeReport
from thoth.train.league.standings import standings
from thoth.train.league.strength_point import StrengthPoint
from toychase.toy_side import ToySide

NAMES = ["runner_ratings", "chaser_ratings", "runner_strength", "chaser_strength", "payoff"]


def test_the_fixed_pool_is_the_other_sides_pool_its_bots_and_checkpoints(tmp_path):
    imported = saveCheckpoint(tmp_path / "seeds" / "old-chaser.pt", ToySide.chaser)
    lg = newLeague(tmp_path, imports=[str(imported)])
    lg.run(generations=1)
    r = lg.registry
    assert [p.name for p in pool(GAME, r, ToySide.runner)] == POOLS[ToySide.chaser] + ["import-old-chaser"]
    assert [p.name for p in pool(GAME, r, ToySide.chaser)] == POOLS[ToySide.runner]


def test_strength_is_each_snapshots_record_against_the_fixed_pool(tmp_path):
    lg = newLeague(tmp_path, score=networkVsBots)
    lg.run(generations=2)
    r = lg.registry
    for side in ToySide:
        points = strengthPoints(GAME, r, side)
        assert [p.playerId for p in points] == [p.id for p in networks(r, side)]
        assert {Role.main, Role.leagueExploiter} <= {p.role for p in points}
        # the runner networks: 30%, 80%, 30% against the chaser bots, the mains on 100 games each
        expected = 1.4 / 3 if side == ToySide.runner else 0.8
        mains = [p for p in points if p.role == Role.main]
        assert all(p.games == 100 * len(pool(GAME, r, side)) for p in mains)
        assert all(p.rate == pytest.approx(expected, abs=0.01) for p in mains)
        assert all(p.interval[0] < p.rate < p.interval[1] for p in points if p.games)


def test_a_strength_interval_is_wilsons():
    assert StrengthPoint(1, 1, Role.main, 0, 0).interval == (0.0, 1.0)
    low, high = StrengthPoint(1, 1, Role.main, 0, 20).interval
    assert low == 0.0 and high == pytest.approx(0.167, abs=0.001)  # two standard errors (NOISE_Z)
    low, high = StrengthPoint(1, 1, Role.main, 10, 20).interval
    assert (low, high) == (pytest.approx(0.296, abs=0.001), pytest.approx(0.704, abs=0.001))


def test_the_summary_waits_for_enough_generations_then_says_whether_the_league_learns(tmp_path):
    lg = newLeague(tmp_path, score=byStrength(laterChampionsAreStronger))
    lg.run(generations=2)
    assert summary(GAME, lg.registry).splitlines()[-1] == "verdict: too early to tell (fewer than 4 generations)"
    lg.run(generations=2)
    text = summary(GAME, lg.registry)
    assert text.splitlines()[0].startswith("runner: main against its fixed pool")
    assert "best of the last 3 generations" in text and "(ahead beyond noise)" in text
    assert text.splitlines()[-1] == "verdict: still learning"  # the newest rate above the older players


def networksNeverBeatTheBots(runner: str, chaser: str) -> float:
    """The bots play pennies; every network loses to every bot and draws with networks."""
    if isNetwork(runner) and isNetwork(chaser):
        return 0.5
    if isNetwork(runner):
        return 0.0
    if isNetwork(chaser):
        return 1.0
    return penniesScore(runner, chaser)


def test_the_summary_calls_a_league_that_stopped_learning_stalling(tmp_path):
    lg = newLeague(tmp_path, score=networksNeverBeatTheBots)
    lg.run(generations=4)
    assert summary(GAME, lg.registry).splitlines()[-1].startswith("verdict: stalling")


def test_a_league_without_a_set_length_stops_at_its_first_stalling_verdict_and_stays_stopped(tmp_path):
    lg = newLeague(tmp_path, score=networksNeverBeatTheBots)
    lg.run()
    assert len(lg.registry.generations.all(finishedOnly=True)) == 4  # too early to tell before its 4th
    assert summary(GAME, lg.registry).splitlines()[-1].startswith("verdict: stalling")
    lg.run()  # resumed: it has stalled already
    assert len(lg.registry.generations.all(finishedOnly=True)) == 4


def laterChampionsAreBarelyStronger(spec: str) -> float:
    """A hidden strength: networks above the bots, each generation a little (within noise) above the last."""
    generation = generationOf(spec)
    return 1.0 + 0.02 * (generation or 0) if isNetwork(spec) else 0.0


def test_newest_snapshots_that_only_tie_the_older_ones_are_not_learning(tmp_path):
    lg = newLeague(tmp_path, score=byStrength(laterChampionsAreBarelyStronger))
    lg.run(generations=4)
    text = summary(GAME, lg.registry)
    assert "(level with it)" in text
    assert text.splitlines()[-1].startswith("verdict: stalling")


def theOracleWinsMostGames(runner: str, chaser: str) -> float:
    """The bots play pennies, networks are even, and the chaser's benchmark wins 80% of its games."""
    return 0.2 if chaser == "oracle" else penniesScore(runner, chaser)


def test_a_sides_benchmark_plays_every_player_of_the_other_side_once_and_the_summary_gives_its_rating(tmp_path):
    lg = newLeague(tmp_path, score=theOracleWinsMostGames, poolGames=10, benchmarks={"chaser": "oracle"})
    lg.run(generations=2)
    r = lg.registry
    played = [m.opponentId for m in r.benchmarks.of(ToySide.chaser, "oracle")]
    assert sorted(played) == sorted(
        p.id for p in r.population.players(ToySide.runner)
    )  # each once, whatever generation
    assert all(m.games == 10 and m.wins == 8 for m in r.benchmarks.of(ToySide.chaser, "oracle"))
    assert r.benchmarks.latest(ToySide.runner) is None  # the runner has no benchmark
    assert "oracle" not in [p.name for p in r.population.players(ToySide.chaser)]  # never a player
    lines = summary(GAME, r).splitlines()
    rating = ratingText(LeagueRatings.of(r, ToySide.runner).benchmark(ToySide.chaser, "oracle"))
    assert lines[1].endswith(f"; the oracle bot, which knows what chaser can't, rated {rating}")
    assert "oracle" not in lines[0]


def test_the_ratings_plot_rates_every_snapshot_between_the_best_of_its_pool_and_its_benchmark(tmp_path):
    lg = newLeague(tmp_path, score=theOracleWinsMostGames, poolGames=10, benchmarks={"chaser": "oracle"})
    lg.run(generations=2)
    r = lg.registry
    points = ratingPoints(GAME, r, ToySide.chaser)
    assert [p.playerId for p in points] == [p.id for p in networks(r, ToySide.chaser)]  # every snapshot, oldest first
    assert {p.generation for p in points} == {1, 2}
    best, benchmark = present(poolBest(GAME, r, ToySide.chaser)), present(benchmarkRating(GAME, r, ToySide.chaser))
    assert best[0].name in POOLS[ToySide.chaser] and benchmark[0] == "oracle"
    assert benchmark[1].value > max(p.rating.value for p in points) > best[1].value - best[1].margin
    assert benchmarkRating(GAME, r, ToySide.runner) is None  # the runner has no benchmark: no upper line


def test_without_pool_games_no_benchmark_plays(tmp_path):
    lg = newLeague(tmp_path, score=theOracleWinsMostGames, poolGames=0, benchmarks={"chaser": "oracle"})
    lg.run(generations=1)
    assert lg.registry.benchmarks.of(ToySide.chaser, "oracle") == []
    assert "oracle" not in summary(GAME, lg.registry)


def test_the_progress_figures_and_the_report(tmp_path):
    lg = newLeague(tmp_path, score=byStrength(laterChampionsAreStronger))
    lg.run(generations=2)
    figures = progressFigures(GAME, lg.registry, lg.config.worstCaseGames)
    assert list(figures) == NAMES
    assert all(figure.axes for figure in figures.values())
    written = writeReport(GAME, lg.registry, tmp_path / "report", lg.config.worstCaseGames)
    assert [p.name for p in written] == [f"{name}.png" for name in NAMES] + ["summary.txt"]
    assert all(p.stat().st_size > 1000 for p in written[:-1])
    text = written[-1].read_text()
    assert text.startswith(f"after 2 generations\n{summary(GAME, lg.registry)}\n")
    assert standings(lg.registry, GAME.sides, lg.config.worstCaseGames) in text  # who is in the league, best first


def test_tensorboard_shows_the_progress_plots_every_generation(tmp_path):
    lg = newLeague(tmp_path, name="plots", score=networkVsBots, progressPlots=True)
    lg.run(generations=2)
    events = tensorBoardEvents(tmp_path, "plots")
    assert set(events.Tags()["images"]) == {f"progress/{name}" for name in NAMES}
    assert [e.step for e in events.Images("progress/runner_strength")] == [1, 2]
