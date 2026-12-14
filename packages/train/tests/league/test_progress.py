"""The league's progress plots and the data behind them (progress.py, progress_plots.py)."""

import pytest

from packages.train.tests.league.helpers import (
    GAME,
    POOLS,
    byStrength,
    generationOf,
    isLeagueExploiter,
    isNetwork,
    laterChampionsAreStronger,
    networks,
    networkVsBots,
    newLeague,
    penniesScore,
    saveCheckpoint,
    tensorBoardEvents,
)
from whitechapel.toy.toy_side import ToySide
from whitechapel.train.league.models import Role
from whitechapel.train.league.progress import (
    CATEGORIES,
    boundsRows,
    exploitability,
    nashByCategory,
    nashRows,
    pool,
    strengthPoints,
    summary,
)
from whitechapel.train.league.progress_plots import progressFigures, writeReport
from whitechapel.train.league.standings import standings
from whitechapel.train.league.strength_point import StrengthPoint

NAMES = [
    "runner_bounds",
    "chaser_bounds",
    "runner_strength",
    "chaser_strength",
    "exploitability",
    "runner_nash_by_role",
    "chaser_nash_by_role",
    "runner_nash_mix",
    "chaser_nash_mix",
    "payoff",
]


def test_the_nash_rows_are_the_mix_each_generation_ended_with_over_every_player_id(tmp_path):
    lg = newLeague(tmp_path, score=byStrength(laterChampionsAreStronger))
    lg.run(generations=2)
    r = lg.registry
    for side in ToySide:
        ids, rows = nashRows(r, side)
        assert ids == [p.id for p in r.population.players(side, activeOnly=False)]  # in the order they joined
        assert [g for g, _ in rows] == [0, 1, 2]
        for g, weights in rows:
            assert sum(weights) == pytest.approx(1.0)
            if g < 2:  # the mix a generation ended with is the next one's start
                assert weights == pytest.approx([r.generations.startMix(g + 1).get(i, 0.0) for i in ids])
        assert rows[-1][1] == pytest.approx(
            [r.population.player(i).weight if r.population.player(i).active else 0.0 for i in ids]
        )
        # later players are stronger: the last mix is all on the newest snapshots
        newest = max(i for i, w in zip(ids, rows[-1][1], strict=True) if w > 0.5)
        assert r.population.player(newest).generation == 2


def test_a_new_league_has_one_nash_row_from_its_bootstrap(tmp_path):
    lg = newLeague(tmp_path)
    lg.bootstrap()
    ids, rows = nashRows(lg.registry, ToySide.runner)
    assert len(ids) == 2 and [g for g, _ in rows] == [0] and sum(rows[0][1]) == pytest.approx(1.0)
    ((generation, sums),) = nashByCategory(lg.registry, ToySide.runner)
    assert generation == 0 and sums == pytest.approx({**dict.fromkeys(CATEGORIES, 0.0), "bots": 1.0})


def test_the_nash_mix_by_role_sums_each_generations_weights_by_kind_of_player(tmp_path):
    lg = newLeague(tmp_path, score=byStrength(laterChampionsAreStronger))
    lg.run(generations=3)
    for side in ToySide:
        rows = nashByCategory(lg.registry, side)
        assert [g for g, _ in rows] == [0, 1, 2, 3]
        assert all(list(sums) == CATEGORIES and sum(sums.values()) == pytest.approx(1.0) for _, sums in rows)
        assert rows[0][1]["bots"] == pytest.approx(1.0) and rows[-1][1]["bots"] == pytest.approx(0.0)


def test_the_fixed_pool_is_the_other_sides_pool_its_bots_and_checkpoints(tmp_path):
    imported = saveCheckpoint(tmp_path / "seeds" / "old-chaser.pt", ToySide.chaser)
    lg = newLeague(tmp_path, imports=[str(imported)])
    lg.run(generations=1)
    r = lg.registry
    assert [p.name for p in pool(r, ToySide.runner)] == POOLS[ToySide.chaser] + ["import-old-chaser"]
    assert [p.name for p in pool(r, ToySide.chaser)] == POOLS[ToySide.runner]


def test_strength_is_each_snapshots_record_against_the_fixed_pool(tmp_path):
    lg = newLeague(tmp_path, score=networkVsBots)
    lg.run(generations=2)
    r = lg.registry
    for side in ToySide:
        points = strengthPoints(GAME, r, side)
        assert [p.playerId for p in points] == [p.id for p in networks(r, side, activeOnly=False)]
        assert {Role.main, Role.leagueExploiter} <= {p.role for p in points}
        expected = (
            1.4 / 3 if side == ToySide.runner else 0.8
        )  # the runner networks: 30%, 80%, 30% against the chaser bots
        assert all(p.rate == pytest.approx(expected) and p.games == 10 * len(pool(r, side)) for p in points)
        assert all(p.interval[0] < p.rate < p.interval[1] for p in points)


def test_a_strength_interval_is_wilsons():
    assert StrengthPoint(1, 1, Role.main, 0, 0, active=True).interval == (0.0, 1.0)
    low, high = StrengthPoint(1, 1, Role.main, 0, 20, active=True).interval
    assert low == 0.0 and high == pytest.approx(0.167, abs=0.001)  # two standard errors (NOISE_Z)
    low, high = StrengthPoint(1, 1, Role.main, 10, 20, active=True).interval
    assert (low, high) == (pytest.approx(0.296, abs=0.001), pytest.approx(0.704, abs=0.001))


def leagueExploitersWin(runner: str, chaser: str) -> float:
    """The bots play pennies; a league exploiter wins 90% of its games; other networks are even."""
    if isLeagueExploiter(runner):
        return 0.9
    if isLeagueExploiter(chaser):
        return 0.1
    if isNetwork(runner) or isNetwork(chaser):
        return 0.5
    return penniesScore(runner, chaser)


def test_exploitability_is_what_each_league_exploiter_gains_on_its_start_mix(tmp_path):
    lg = newLeague(tmp_path, score=leagueExploitersWin)
    lg.run(generations=1)
    # generation 1 starts from the bots' pennies equilibrium, where the runner wins 48%: the runner
    # league exploiter wins 90% against the chaser mix, the chaser one 90% against the runner's
    ((generation, runner, chaser),) = exploitability(GAME, lg.registry)
    assert generation == 1
    assert runner == pytest.approx(0.9 - 0.48) and chaser == pytest.approx(0.9 - 0.52)


def test_without_league_exploiters_there_is_no_exploitability(tmp_path):
    lg = newLeague(tmp_path, leagueExploiters=False)
    lg.run(generations=1)
    assert exploitability(GAME, lg.registry) == [(1, None, None)]


def test_imports_are_never_pruned(tmp_path):  # they are part of the fixed pool
    imported = saveCheckpoint(tmp_path / "seeds" / "old-runner.pt", ToySide.runner)
    lg = newLeague(
        tmp_path, score=byStrength(laterChampionsAreStronger), imports=[str(imported)], maxNetworks=0, pruneAfter=1
    )
    lg.run(generations=4)
    r = lg.registry
    assert next(p for p in networks(r, ToySide.runner, activeOnly=False) if p.role is None).active
    assert len(networks(r, ToySide.runner)) < len(networks(r, ToySide.runner, activeOnly=False))  # others were pruned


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


def laterChampionsAreBarelyStronger(spec: str) -> float:
    """A hidden strength: networks above the bots, each generation a little (within noise) above the last."""
    generation = generationOf(spec)
    return 1.0 + 0.2 * (generation or 0) if isNetwork(spec) else 0.0


def test_newest_snapshots_that_only_tie_the_older_ones_are_not_learning(tmp_path):
    lg = newLeague(tmp_path, score=byStrength(laterChampionsAreBarelyStronger))
    lg.run(generations=4)
    since = lg.registry.generations.all(finishedOnly=True)[-1].id - 3
    recent = {
        side: sum(
            p.weight for p in lg.registry.population.players(side) if p.generation is not None and p.generation > since
        )
        for side in GAME.sides
    }
    assert max(recent.values()) >= 0.5  # the newest hold the Nash mix, as equals do
    text = summary(GAME, lg.registry)
    assert "(level with it)" in text
    assert text.splitlines()[-1].startswith("verdict: stalling")


def theOracleWinsMostGames(runner: str, chaser: str) -> float:
    """The bots play pennies, networks are even, and the chaser's benchmark wins 80% of its games."""
    return 0.2 if chaser == "oracle" else penniesScore(runner, chaser)


def test_a_sides_benchmark_plays_every_player_of_the_other_side_once_and_the_summary_gives_its_rate(tmp_path):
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
    assert lines[1].endswith("; the oracle bot, which knows what chaser can't, 80% against runner's Nash mix")
    assert "oracle" not in lines[0]


def test_the_bounds_are_the_main_between_the_best_of_its_pool_and_its_benchmark(tmp_path):
    lg = newLeague(tmp_path, score=theOracleWinsMostGames, poolGames=10, benchmarks={"chaser": "oracle"})
    lg.run(generations=2)
    rows = boundsRows(lg.registry, ToySide.chaser)
    assert [g for g, *_ in rows] == [0, 1, 2]
    assert rows[0][1] is None and all(main is not None for _, main, _, _ in rows[1:])  # no main before generation 1
    assert all(benchmark == pytest.approx(0.8) for *_, benchmark in rows)  # the upper line
    assert all(best is not None and best <= 0.8 for _, _, best, _ in rows)  # the lower line: the best bot
    assert all(benchmark is None for *_, benchmark in boundsRows(lg.registry, ToySide.runner))  # none to draw


def test_without_pool_games_no_benchmark_plays(tmp_path):
    lg = newLeague(tmp_path, score=theOracleWinsMostGames, benchmarks={"chaser": "oracle"})  # poolGames 0
    lg.run(generations=1)
    assert lg.registry.benchmarks.of(ToySide.chaser, "oracle") == []
    assert "oracle" not in summary(GAME, lg.registry)


def test_the_progress_figures_and_the_report(tmp_path):
    lg = newLeague(tmp_path, score=byStrength(laterChampionsAreStronger))
    lg.run(generations=2)
    figures = progressFigures(GAME, lg.registry)
    assert list(figures) == NAMES
    assert all(figure.axes for figure in figures.values())
    written = writeReport(GAME, lg.registry, tmp_path / "report")
    assert [p.name for p in written] == [f"{name}.png" for name in NAMES] + ["summary.txt"]
    assert all(p.stat().st_size > 1000 for p in written[:-1])
    text = written[-1].read_text()
    assert text.startswith(f"after 2 generations\n{summary(GAME, lg.registry)}\n")
    assert standings(lg.registry, GAME.sides) in text  # who is in the league, best first


def test_tensorboard_shows_the_progress_plots_every_generation(tmp_path):
    lg = newLeague(tmp_path, name="plots", score=networkVsBots, progressPlots=True)
    lg.run(generations=2)
    events = tensorBoardEvents(tmp_path, "plots")
    assert set(events.Tags()["images"]) == {f"progress/{name}" for name in NAMES}
    assert [e.step for e in events.Images("progress/runner_strength")] == [1, 2]
