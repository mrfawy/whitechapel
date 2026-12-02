"""The league's progress plots and the data behind them (progress.py, progress_plots.py)."""

import pytest

pytest.importorskip("tianshou")  # needs the train group

from rl.side import Side
from tests.present import present
from tests.rl.league.helpers import (
    byStrength,
    laterChampionsAreStronger,
    networks,
    networkVsBots,
    newLeague,
    tensorBoardEvents,
)
from training.league.meta_game import MetaGame
from training.league.models import PlayerKind
from training.league.progress import SENSIBLE_BOT, botReference, nashRows, ratingPoints, sensibleBot
from training.league.progress_plots import progressFigures, writeReport

NAMES = [f"{side.value}_{plot}" for side in Side for plot in ("nash_mix", "ratings", "vs_bot")]


def test_the_nash_rows_are_the_mix_each_generation_ended_with_over_every_player_id(tmp_path):
    lg = newLeague(tmp_path, score=byStrength(laterChampionsAreStronger))
    lg.run(generations=2)
    r = lg.registry
    for side in Side:
        ids, rows = nashRows(r, side)
        assert ids == [p.id for p in r.players(side, activeOnly=False)]  # in the order they joined
        assert [g for g, _ in rows] == [0, 1, 2]
        for g, weights in rows:
            assert sum(weights) == pytest.approx(1.0)
            if g < 2:  # the mix a generation ended with is the next one's start
                assert weights == pytest.approx([r.startMix(g + 1).get(i, 0.0) for i in ids])
        assert rows[-1][1] == pytest.approx([r.player(i).weight if r.player(i).active else 0.0 for i in ids])
        # later players are stronger: the last mix is all on the newest snapshots
        newest = max(i for i, w in zip(ids, rows[-1][1], strict=True) if w > 0.5)
        assert r.player(newest).generation == 2


def test_a_new_league_has_one_nash_row_from_its_bootstrap(tmp_path):
    lg = newLeague(tmp_path)
    lg.bootstrap()
    ids, rows = nashRows(lg.registry, Side.jack)
    assert len(ids) == 4 and [g for g, _ in rows] == [0] and sum(rows[0][1]) == pytest.approx(1.0)


def test_rating_points_are_every_snapshot_with_its_rating_and_its_rate_against_the_sensible_bot(tmp_path):
    lg = newLeague(tmp_path, score=networkVsBots, maxNetworks=1, pruneAfter=1)
    lg.run(generations=3)
    r = lg.registry
    table = MetaGame.of(r.players(Side.jack), r.players(Side.police), r.matches())
    for side in Side:
        points = ratingPoints(r, side)
        snapshots = [p for p in r.players(side, activeOnly=False) if p.role is not None]
        assert [p.playerId for p in points] == [s.id for s in snapshots]
        bot = r.player(present(sensibleBot(r, side.opponent)))
        assert bot.name == SENSIBLE_BOT[side.opponent]
        for point, snapshot in zip(points, snapshots, strict=True):
            assert (point.generation, point.role, point.rating) == (snapshot.generation, snapshot.role, snapshot.rating)
            assert point.active == snapshot.active
            if snapshot.active:
                assert point.vsBot == pytest.approx(table.winRate(snapshot, bot))
        assert any(not p.active for p in points)  # pruned ones stay on the plot
    assert all(p.vsBot == pytest.approx(0.3) for p in ratingPoints(r, Side.jack))  # Jack networks vs heuristic
    assert all(p.vsBot == pytest.approx(0.8) for p in ratingPoints(r, Side.police))  # police networks vs evasive


def test_the_reference_is_the_sides_sensible_bot(tmp_path):
    lg = newLeague(tmp_path, score=networkVsBots)
    lg.run(generations=1)
    r = lg.registry
    evasive = next(p for p in r.players(Side.jack) if p.kind == PlayerKind.bot and p.name == "evasive")
    rating, vsHeuristic = botReference(r, Side.jack)
    assert rating == pytest.approx(evasive.rating) and vsHeuristic == pytest.approx(0.3)  # pennies: evasive 30%


def test_the_progress_figures_and_the_report(tmp_path):
    lg = newLeague(tmp_path, score=byStrength(laterChampionsAreStronger))
    lg.run(generations=2)
    figures = progressFigures(lg.registry)
    assert list(figures) == NAMES
    assert all(figure.axes for figure in figures.values())
    written = writeReport(lg.registry, tmp_path / "report")
    assert [p.name for p in written] == [f"{name}.png" for name in NAMES]
    assert all(p.stat().st_size > 1000 for p in written)


def test_tensorboard_shows_the_progress_plots_every_generation(tmp_path):
    lg = newLeague(tmp_path, name="plots", score=networkVsBots, progressPlots=True)
    lg.run(generations=2)
    events = tensorBoardEvents(tmp_path, "plots")
    assert set(events.Tags()["images"]) == {f"progress/{name}" for name in NAMES}
    assert [e.step for e in events.Images("progress/jack_nash_mix")] == [1, 2]
    assert len(networks(lg.registry, Side.jack)) >= 2
