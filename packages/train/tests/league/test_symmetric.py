"""A league of a symmetric game (Connect Four): one population plays both
seats, against itself (core/population.py)."""

from pathlib import Path

import numpy as np
import pytest

from packages.train.tests.league.helpers import (
    baseOf,
    callsOf,
    champions,
    isNetwork,
    mixOf,
    newLeague,
    saveCheckpoint,
    seatsOf,
    standingsRows,
    weightsNow,
)
from whitechapel.core.population import populationsOf
from whitechapel.core.testing.present import present
from whitechapel.toy.toy import CONNECT_FOUR, PLAYERS
from whitechapel.train.league import match_seeds
from whitechapel.train.league.deployment import deploymentScores
from whitechapel.train.league.match_totals import MatchTotals
from whitechapel.train.league.models import Role
from whitechapel.train.league.standings import standings

ROLES_IN_ORDER = [Role.main, Role.exploiter, Role.leagueExploiter]
BOTS = {("greedy", "random"): 0.8, ("random", "greedy"): 0.2}  # greedy wins 80% from either seat


def networksBeatTheBots(first: str, second: str) -> float:
    """The first seat's share: greedy beats random 80% from either seat, a
    network beats either bot 70% from either seat, and networks are even."""
    if isNetwork(first) and isNetwork(second):
        return 0.5
    if isNetwork(first):
        return 0.7
    if isNetwork(second):
        return 0.3
    return BOTS.get((first, second), 0.5)


def connectFourLeague(tmp_path: Path, **config):
    """A scripted Connect Four league, its pool the two bots (greedy first)."""
    return newLeague(tmp_path, score=networksBeatTheBots, game=CONNECT_FOUR, **config)


def test_a_symmetric_leagues_pairs_play_from_both_seats_on_the_same_seeds_splitting_the_games(tmp_path):
    lg = connectFourLeague(tmp_path, cellBatch=11, cellCap=11)
    lg.bootstrap()
    r = lg.registry
    greedy, random = r.players.all(PLAYERS)
    played = r.matches.all()
    # each way round, the first seating taking the odd game
    assert [(m.firstId, m.secondId, m.games) for m in played] == [(greedy.id, random.id, 6), (random.id, greedy.id, 5)]
    assert lg.fakeMatches.calls == [("greedy", "random"), ("random", "greedy")]
    assert {m.seed for m in played} == {match_seeds.matchSeed(greedy.id, random.id)}  # the same setups
    record = MatchTotals(played).record(greedy.id, random.id)  # both seats added up
    assert (record.games, record.wins) == (11, 5 + 4)  # 80% of 6 rounds to 5, 20% of 5 lost is 1


def test_a_symmetric_leagues_table_is_square_with_one_nash_mix(tmp_path):
    lg = connectFourLeague(tmp_path)
    lg.bootstrap()
    table = lg.roster.table()
    greedy, random = table.rows
    assert [p.id for p in table.columns] == [greedy.id, random.id]  # its one population against itself
    assert table.wins == pytest.approx(np.array([[0.5, 0.8], [0.2, 0.5]]))  # a player against itself: one half
    equilibrium = table.solve()
    assert list(equilibrium.weights) == list(equilibrium.ratings) == [PLAYERS.name]
    assert equilibrium.of(PLAYERS).weights == pytest.approx({greedy.id: 1.0, random.id: 0.0})
    assert equilibrium.of(PLAYERS).ratings == pytest.approx({greedy.id: 0.5, random.id: 0.2})
    assert equilibrium.value == pytest.approx(0.5)  # the game is fair between equals
    assert weightsNow(lg.registry, PLAYERS) == pytest.approx({"greedy": 1.0, "random": 0.0})


def test_a_symmetric_generation_trains_its_main_and_exploiters_against_its_own_population(tmp_path):
    lg = connectFourLeague(tmp_path)
    lg.run(generations=1)
    r = lg.registry
    calls = lg.fakeTrainer.calls
    assert [(c.generation, c.population, c.role) for c in calls] == [(1, PLAYERS, role) for role in ROLES_IN_ORDER]
    assert all(seatsOf(c.mix) == set(CONNECT_FOUR.sides) for c in calls)  # its opponents play either seat
    assert all(c.config.init == baseOf(tmp_path, PLAYERS) for c in calls)
    main = present(r.players.latestChampion(PLAYERS))
    mainCall, exploiterCall, leagueExploiterCall = calls
    assert mixOf(mainCall) == pytest.approx({"greedy": 1.0})  # its own population's Nash mix
    assert mixOf(exploiterCall) == pytest.approx({main.spec: 1.0})  # its own population's new main
    assert mixOf(leagueExploiterCall) == pytest.approx({"greedy": 1.0})
    base = baseOf(tmp_path, PLAYERS)
    assert {(base, main.spec), (main.spec, base)} <= set(lg.fakeMatches.calls)  # the probe, from both seats
    assert {p.population for p in champions(r, 1)} == {PLAYERS.name}


def test_a_symmetric_main_plays_its_own_latest_snapshot_as_self_play(tmp_path):
    lg = connectFourLeague(tmp_path, mainExploiters=False, leagueExploiters=False)
    lg.run(generations=2)
    first = present(lg.registry.generations.response(1, PLAYERS))
    parent = lg.registry.players.player(present(first.championId))
    call = callsOf(lg.fakeTrainer, Role.main)[-1]
    assert call.generation == 2 and call.config.init == parent.path  # it continues from its parent ...
    assert mixOf(call)[parent.spec] >= 0.35  # ... and plays it: the self-play share


def test_a_symmetric_benchmark_plays_each_player_from_both_seats(tmp_path):
    benchmark = str(saveCheckpoint(tmp_path / "benchmark" / "player.pt", PLAYERS, game=CONNECT_FOUR))
    lg = connectFourLeague(tmp_path, benchmarks={PLAYERS.name: benchmark}, cellBatch=20, supportCap=20)
    lg.run(generations=1)
    r = lg.registry
    played = r.benchmarks.of(PLAYERS, benchmark)
    assert sorted((m.opponentId, m.benchmarkFirst) for m in played) == sorted(
        (p.id, first) for p in r.players.all(PLAYERS) for first in (True, False)
    )
    assert all(m.games == 10 for m in played)  # a batch of 20 split between the seats
    bots = {p.id for p in r.players.all(PLAYERS) if not isNetwork(p.spec)}
    assert all(m.wins == 7 for m in played if m.opponentId in bots)  # a network's 70% from either seat
    assert benchmark not in [p.spec for p in r.players.all(PLAYERS)]  # never a player


def test_a_symmetric_league_deploys_its_one_pick_as_player_pt(tmp_path):
    lg = connectFourLeague(tmp_path)
    lg.run(generations=1)
    deploy = lg.config.deployFolder
    pick = deploymentScores(lg.registry, PLAYERS)[0]
    assert sorted(p.name for p in deploy.iterdir()) == ["pick.txt", "player.pt"]
    assert (deploy / "player.pt").read_bytes() == Path(present(pick.player.path)).read_bytes()
    assert f"player: {pick.player.name}" in (deploy / "pick.txt").read_text()
    assert pick.worstCase == pytest.approx(0.5)  # 70% against the bots, even with the league exploiter


def test_a_symmetric_leagues_standings_list_its_one_population_and_a_worst_case_against_others(tmp_path):
    lg = connectFourLeague(tmp_path)
    lg.bootstrap()
    text = standings(lg.registry, populationsOf(CONNECT_FOUR))
    assert text.count("rating  weight   worst  role") == 1
    rows = standingsRows(text, PLAYERS)
    assert [(row[4], row[2]) for row in rows] == [("greedy", "80%"), ("random", "20%")]  # never against itself


def test_a_symmetric_generations_verdict_plays_each_pool_player_from_both_seats_on_the_same_games(tmp_path):
    lg = connectFourLeague(tmp_path, poolBatch=20, poolMargin=0.0, poolCap=40, mainExploiters=False)
    lg.run(generations=2)
    r = lg.registry
    verdict = present(r.poolVerdicts.of(2, PLAYERS))
    first, second = (present(present(r.generations.response(g, PLAYERS)).championId) for g in (1, 2))
    assert (verdict.candidateId, verdict.incumbentId, verdict.stopped) == (second, first, "the cap")
    bots = [p.id for p in r.players.all(PLAYERS) if not isNetwork(p.spec)]
    # two batches of 20 each, 5 games a batch against each bot from each seat, on the same seeds for both
    expected = []
    for o in bots:
        for seat in (True, False):
            expected += [(o, seat, match_seeds.poolSeed(2, o, first=seat) + done) for done in (0, 5)]
    assert verdictSeeds(r, first) == verdictSeeds(r, second) == sorted(expected)


def verdictSeeds(r, playerId: int) -> list[tuple[int, bool, int]]:
    """The player's matches of generation 2's verdict: (opponent, whether it took the first seat, seed)."""
    games = [m for m in r.matches.all() if m.seed >= match_seeds.poolSeed(2, 0, first=True)]
    asFirst = [(m.secondId, True, m.seed) for m in games if m.firstId == playerId]
    return sorted(asFirst + [(m.firstId, False, m.seed) for m in games if m.secondId == playerId])
