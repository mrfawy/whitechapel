"""Each population's deployment pick (deployment.py, make league-best)."""

from pathlib import Path

import pytest

from packages.train.tests.league.helpers import POPULATIONS, generationOf, networkVsBots, newLeague
from whitechapel.core.testing.present import present
from whitechapel.toy.toy import CHASERS, RUNNERS
from whitechapel.train.league.deployment import deploymentScores, export
from whitechapel.train.league.models import Role
from whitechapel.train.league.standings import standings


def test_deployment_scores_rate_every_active_main_against_every_opponent_it_played(tmp_path):
    lg = newLeague(tmp_path, score=networkVsBots, mainExploiters=False, leagueExploiters=False)
    lg.run(generations=2)
    r = lg.registry
    scores = deploymentScores(r, RUNNERS)
    assert {s.player.id for s in scores} == {p.id for p in r.players.all(RUNNERS) if p.role == Role.main}
    for score in scores:  # random chaser 80%, the other chaser bots 30%, chaser networks 50%
        played = {m.secondId for m in r.matches.all() if m.firstId == score.player.id}
        assert score.opponents == len(played)
        assert score.worstCase == pytest.approx(0.3, abs=0.03)  # each batch's wins rounded
        assert 0.3 < score.average < 0.8


def test_deployment_scores_count_opponents_since_pruned(tmp_path):
    lg = newLeague(tmp_path, score=networkVsBots, maxNetworks=2, pruneAfter=1)
    lg.run(generations=3)
    r = lg.registry
    for score in deploymentScores(r, CHASERS):
        played = {m.firstId for m in r.matches.all() if m.secondId == score.player.id}
        assert score.opponents == len(played) > len(r.players.all(RUNNERS))  # some opponents were pruned since


def test_deployment_scores_leave_out_pruned_mains(tmp_path):
    lg = newLeague(tmp_path, score=networkVsBots, maxNetworks=0, pruneAfter=1)
    lg.run(generations=3)
    r = lg.registry
    for players in POPULATIONS:
        mains = [p for p in r.players.all(players, activeOnly=False) if p.role == Role.main]
        retired = {p.id for p in mains if not p.active}
        assert retired  # some mains were pruned ...
        assert {s.player.id for s in deploymentScores(r, players)} == {p.id for p in mains if p.active}  # ... left out


def test_deployment_scores_put_the_best_worst_case_first(tmp_path):
    def laterChaserMainsHoldBetter(runner: str, chaser: str) -> float:
        generation = generationOf(chaser)
        if generation is not None and "/runs/" in chaser and "exploiter" not in chaser:
            return 0.6 - 0.2 * generation  # generation 1 concedes 40%, generation 2 concedes 20%
        return networkVsBots(runner, chaser)

    lg = newLeague(tmp_path, score=laterChaserMainsHoldBetter, mainExploiters=False, leagueExploiters=False)
    lg.run(generations=2)
    scores = deploymentScores(lg.registry, CHASERS)
    assert [s.player.generation for s in scores] == [2, 1]
    assert [s.worstCase for s in scores] == [pytest.approx(0.8), pytest.approx(0.6)]


def test_export_copies_each_populations_pick_with_a_summary(tmp_path):
    lg = newLeague(tmp_path, score=networkVsBots)
    lg.run(generations=2)
    r = lg.registry
    summary = export(r, POPULATIONS, tmp_path / "deploy")
    for players in POPULATIONS:
        pick = deploymentScores(r, players)[0]
        copied = tmp_path / "deploy" / f"{players.name}.pt"
        assert copied.read_bytes() == Path(str(pick.player.path)).read_bytes()
        assert f"{players.name}: {pick.player.name}" in summary and f"worst case {pick.worstCase:.0%}" in summary
    assert (tmp_path / "deploy" / "pick.txt").read_text() == summary + "\n"


def test_export_before_any_generation_says_so(tmp_path):
    lg = newLeague(tmp_path)
    lg.bootstrap()
    summary = export(lg.registry, POPULATIONS, tmp_path / "deploy")
    assert "player.runner: no main yet" in summary and "player.chaser: no main yet" in summary
    assert not (tmp_path / "deploy" / "player.runner.pt").exists()


def test_standings_list_the_deployment_pick(tmp_path):
    lg = newLeague(tmp_path, score=networkVsBots, mainExploiters=False, leagueExploiters=False)
    lg.run(generations=1)
    lines = standings(lg.registry, POPULATIONS).splitlines()
    header = next(i for i, line in enumerate(lines) if line.startswith("player.runner deployment pick"))
    main = present(lg.registry.players.latestChampion(RUNNERS))
    worst, average, opponents, name, path = lines[header + 1].split()
    assert (worst, name, path) == ("30%", main.name, main.path)
    assert int(opponents) == len(lg.registry.players.all(CHASERS))
