"""Each side's deployment pick (deployment.py, make league-best)."""

from pathlib import Path

import pytest

from packages.train.tests.league.helpers import GAME, WHOLE_GAMES, generationOf, networkVsBots, newLeague
from thoth.core.testing.present import present
from thoth.train.league.deployment import deploymentScores, export
from thoth.train.league.league_ratings import LeagueRatings, ratingText
from thoth.train.league.models import Role
from thoth.train.league.standings import standings
from toychase.toy_side import ToySide


def test_deployment_scores_rate_every_main_against_every_opponent_it_played(tmp_path):
    lg = newLeague(tmp_path, score=networkVsBots, mainExploiters=False, leagueExploiters=False)
    lg.run(generations=2)
    r = lg.registry
    scores = deploymentScores(r, ToySide.runner, lg.config.worstCaseGames)
    assert {s.player.id for s in scores} == {p.id for p in r.population.players(ToySide.runner) if p.role == Role.main}
    for score in scores:  # random chaser 80%, the other chaser bots 30%, chaser networks 50%
        played = {m.secondId for m in r.matches.all() if m.firstId == score.player.id}
        assert score.opponents == len(played)
        assert score.worstCase == pytest.approx(0.3, abs=WHOLE_GAMES)
        assert 0.3 < score.average < 0.8


def test_deployment_scores_put_the_best_worst_case_first(tmp_path):
    def laterChaserMainsHoldBetter(runner: str, chaser: str) -> float:
        generation = generationOf(chaser)
        if generation is not None and "/runs/" in chaser and "exploiter" not in chaser:
            return 0.6 - 0.2 * generation  # generation 1 concedes 40%, generation 2 concedes 20%
        return networkVsBots(runner, chaser)

    lg = newLeague(tmp_path, score=laterChaserMainsHoldBetter, mainExploiters=False, leagueExploiters=False)
    lg.run(generations=2)
    scores = deploymentScores(lg.registry, ToySide.chaser, lg.config.worstCaseGames)
    assert [s.player.generation for s in scores] == [2, 1]
    assert [s.worstCase for s in scores] == [pytest.approx(0.8, abs=WHOLE_GAMES), pytest.approx(0.6, abs=WHOLE_GAMES)]


def test_export_copies_each_sides_pick_with_a_summary(tmp_path):
    lg = newLeague(tmp_path, score=networkVsBots)
    lg.run(generations=2)
    r = lg.registry
    summary = export(r, GAME.sides, tmp_path / "deploy", lg.config.worstCaseGames)
    for side in ToySide:
        pick = deploymentScores(r, side, lg.config.worstCaseGames)[0]
        copied = tmp_path / "deploy" / f"{side.value}.pt"
        assert copied.read_bytes() == Path(str(pick.player.path)).read_bytes()
        assert f"{side.value}: {pick.player.name}" in summary and f"worst case {pick.worstCase:.0%}" in summary
        assert f"rating {ratingText(LeagueRatings.of(r, ToySide.runner).rating(pick.player))}" in summary
    assert (tmp_path / "deploy" / "pick.txt").read_text() == summary + "\n"


def test_export_before_any_generation_says_so(tmp_path):
    lg = newLeague(tmp_path)
    lg.bootstrap()
    summary = export(lg.registry, GAME.sides, tmp_path / "deploy", lg.config.worstCaseGames)
    assert "runner: no main yet" in summary and "chaser: no main yet" in summary
    assert not (tmp_path / "deploy" / "runner.pt").exists()


def test_standings_list_the_deployment_pick(tmp_path):
    lg = newLeague(tmp_path, score=networkVsBots, mainExploiters=False, leagueExploiters=False)
    lg.run(generations=1)
    lines = standings(lg.registry, GAME.sides, lg.config.worstCaseGames).splitlines()
    header = next(i for i, line in enumerate(lines) if line.startswith("runner deployment pick"))
    main = present(lg.registry.population.latestChampion(ToySide.runner))
    [pick] = deploymentScores(lg.registry, ToySide.runner, lg.config.worstCaseGames)
    worst, average, opponents, name, path = lines[header + 1].split()
    assert (worst, average, int(opponents)) == (f"{pick.worstCase:.0%}", f"{pick.average:.0%}", pick.opponents)
    assert (name, path) == (main.name, main.path)
