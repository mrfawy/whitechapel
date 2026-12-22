"""Pruning: the pure rule (pruning.pruned) and the league's use of it."""

import pytest

from packages.train.tests.league.helpers import (
    POOLS,
    POPULATIONS,
    addChampion,
    byStrength,
    laterChampionsAreStronger,
    networks,
    newLeague,
    snapshotPlayer,
    startMixes,
    transientPlayers,
)
from whitechapel.core.testing.present import present
from whitechapel.toy.toy import CHASERS, RUNNERS
from whitechapel.train.league.equilibrium import Equilibrium
from whitechapel.train.league.mixes import MIN_WEIGHT
from whitechapel.train.league.models import PlayerKind, Role
from whitechapel.train.league.population_equilibrium import PopulationEquilibrium
from whitechapel.train.league.pruning import pruned


def test_pruned_are_the_lowest_rated_of_the_networks_settled_outside_the_mix():
    a, b, c, d = networks = transientPlayers(RUNNERS, 4, firstId=1)
    weights = {a.id: 0.0, b.id: 0.0, c.id: 0.0, d.id: 1.0}  # d is in the mix now
    ratings = {a.id: 0.5, b.id: 0.1, c.id: 0.3, d.id: 0.9}
    out = {p.id: 0.0 for p in networks}
    assert pruned(networks, set(), PopulationEquilibrium(weights, ratings), [out, out], maxNetworks=2) == [b, c]
    assert pruned(networks, set(), PopulationEquilibrium(weights, ratings), [out], maxNetworks=1) == [b, c, a]
    assert pruned(networks, {b.id}, PopulationEquilibrium(weights, ratings), [out], maxNetworks=2) == [
        c,
        a,
    ]  # protected: never
    assert pruned(networks, set(), PopulationEquilibrium(weights, ratings), [out], maxNetworks=4) == []


def test_pruned_networks_were_outside_the_mix_at_the_start_of_every_recent_generation():
    a, b, c = networks = transientPlayers(CHASERS, 3, firstId=1)
    now = {a.id: 0.0, b.id: 0.0, c.id: MIN_WEIGHT / 2}  # below MIN_WEIGHT counts as outside
    ratings = {a.id: 0.1, b.id: 0.2, c.id: 0.3}
    earlier = {a.id: 0.0, b.id: 0.3, c.id: 0.0}  # b was in the mix a generation ago
    newcomer = {a.id: 0.0, b.id: 0.0}  # c wasn't in the league yet: not settled out
    assert pruned(networks, set(), PopulationEquilibrium(now, ratings), [newcomer, earlier], maxNetworks=0) == [a]
    assert pruned(networks, set(), PopulationEquilibrium(now, ratings), [], maxNetworks=0) == [
        a,
        b,
        c,
    ]  # no history to wait for


def test_pruning_lets_a_population_exceed_max_networks_only_by_networks_not_yet_settled_out(tmp_path):
    lg = newLeague(tmp_path, score=byStrength(laterChampionsAreStronger), maxNetworks=3, pruneAfter=2)
    for generation in range(1, 8):
        lg.run(generations=1)
        r = lg.registry
        for players in POPULATIONS:
            active = [p.id for p in networks(r, players)]
            for role in Role:  # each role's latest snapshot stays
                latest = r.players.latestChampion(players, role)
                assert latest is None or latest.id in active
            assert [p.name for p in r.players.all(players) if p.kind == PlayerKind.bot] == POOLS[players]
            # beyond the three kept, only the last two generations' snapshots: not settled out yet
            recent = [p for p in networks(r, players) if present(p.generation) > generation - 2]
            assert len(active) <= 3 + len(recent)
    assert all(
        len(networks(lg.registry, players, activeOnly=False)) > len(networks(lg.registry, players))
        for players in POPULATIONS
    )


def test_pruning_drops_only_networks_settled_outside_the_mix_lowest_rated_first(tmp_path, caplog):
    lg = newLeague(tmp_path, maxNetworks=2, pruneAfter=3)
    r = lg.registry
    latest = addChampion(r, RUNNERS, "latest")
    bot = r.players.add(RUNNERS, PlayerKind.bot, "greedy")
    names = ("in-low", "in-high", "out-high", "out-low", "lately-in", "newcomer")
    ids = {"latest": latest.id, "greedy": bot.id} | {n: snapshotPlayer(r, RUNNERS, n).id for n in names}
    old = {ids[n]: w for n, w in [("greedy", 0.5), ("in-low", 0.3), ("in-high", 0.2)]} | {
        ids[n]: 0.0 for n in ("out-high", "out-low", "latest")
    }
    lately, newcomer = ids["lately-in"], ids["newcomer"]
    generation = startMixes(
        r,
        [
            {**old, lately: 0.0},
            {**old, lately: 0.1},  # in the mix two generations ago
            {**old, lately: 0.0, newcomer: 0.0},  # out, but only for one generation
        ],
    )
    weights = {**old, lately: 0.0, newcomer: MIN_WEIGHT / 2}
    rated = {"greedy": 0.05, "in-low": 0.2, "in-high": 0.6, "out-high": 0.9, "out-low": 0.1}
    ratings = {ids[n]: rated.get(n, 0.0) for n in ids}
    equilibrium = Equilibrium(
        weights={RUNNERS.name: weights, CHASERS.name: {}},
        ratings={RUNNERS.name: ratings, CHASERS.name: {}},
        value=0.5,
    )
    assert set(weights) == set(ids.values())
    lg.roster.prune(RUNNERS, equilibrium, generation.id)
    assert [p.name for p in networks(r, RUNNERS)] == ["latest", "in-low", "in-high", "lately-in", "newcomer"]
    assert r.players.player(bot.id).active  # bots are never pruned
    retired = [line for line in caplog.messages if "pruned" in line]
    assert [line.split()[1] for line in retired] == ["out-low", "out-high"]  # lowest rated first


def test_pruning_never_drops_the_latest_main_or_the_current_exploiter(tmp_path):
    lg = newLeague(tmp_path, maxNetworks=0, pruneAfter=1)
    r = lg.registry
    oldMain = addChampion(r, RUNNERS, "main-1")
    oldExploiter = addChampion(r, RUNNERS, "exploiter-2", role=Role.exploiter)
    main = addChampion(r, RUNNERS, "main-3", parent=oldMain)
    exploiter = addChampion(r, RUNNERS, "exploiter-4", role=Role.exploiter)  # restarted from scratch
    chaserExploiter = addChampion(r, CHASERS, "chaser-exploiter-5", role=Role.exploiter)
    # all four settled outside the mix, the protected two rated lowest: they'd go first
    outside = {p.id: 0.0 for p in (oldMain, oldExploiter, main, exploiter)}
    generation = startMixes(r, [{**outside, chaserExploiter.id: 1.0}])
    equilibrium = Equilibrium(
        weights={RUNNERS.name: outside, CHASERS.name: {chaserExploiter.id: 1.0}},
        ratings={
            RUNNERS.name: {oldMain.id: 0.9, oldExploiter.id: 0.8, main.id: 0.0, exploiter.id: 0.0},
            CHASERS.name: {chaserExploiter.id: 0.5},
        },
        value=0.5,
    )
    lg.roster.prune(RUNNERS, equilibrium, generation.id)
    assert [p.name for p in networks(r, RUNNERS)] == ["main-3", "exploiter-4"]
    assert r.players.player(chaserExploiter.id).active  # the other population is left alone


def test_pruning_counts_only_networks(tmp_path):
    lg = newLeague(tmp_path, maxNetworks=2, pruneAfter=1)
    r = lg.registry
    bots = [r.players.add(CHASERS, PlayerKind.bot, name) for name in POOLS[CHASERS]]
    first = snapshotPlayer(r, CHASERS, "first")
    latest = addChampion(r, CHASERS, "latest")
    runner = r.players.add(RUNNERS, PlayerKind.network, "runner", path="runner.pt")
    everyone = bots + [first, latest]
    generation = startMixes(r, [{**{p.id: 0.0 for p in everyone}, runner.id: 1.0}])
    equilibrium = Equilibrium(
        weights={CHASERS.name: {p.id: 0.0 for p in everyone}, RUNNERS.name: {runner.id: 1.0}},
        ratings={CHASERS.name: {p.id: 0.0 for p in everyone}, RUNNERS.name: {runner.id: 0.5}},
        value=0.5,
    )
    lg.roster.prune(CHASERS, equilibrium, generation.id)
    assert len(r.players.all(CHASERS)) == 5  # two networks and three bots: nothing to prune
    lg.config.maxNetworks = 1
    lg.roster.prune(CHASERS, equilibrium, generation.id)
    assert [p.name for p in r.players.all(CHASERS)] == POOLS[CHASERS] + ["latest"]
    assert r.players.player(runner.id).active  # the other population is left alone


def test_each_generation_records_the_mix_it_starts_from(tmp_path):
    lg = newLeague(tmp_path, score=byStrength(laterChampionsAreStronger))
    lg.run(generations=2)
    r = lg.registry
    for g in (1, 2):
        mix = r.generations.startMix(g)
        before = [p for p in r.players.all(activeOnly=False) if p.generation is None or p.generation < g]
        assert set(mix) == {p.id for p in before}  # every player of the league, zero weights included
        for players in POPULATIONS:
            assert sum(mix[p.id] for p in before if p.population == players.name) == pytest.approx(1.0)
    assert lg.roster.startMix(r.generations.open().id) == r.generations.startMix(
        3
    )  # recorded once: a resumed generation reuses it


def test_a_young_league_prunes_nothing(tmp_path):
    lg = newLeague(tmp_path, score=byStrength(laterChampionsAreStronger), maxNetworks=0, pruneAfter=3)
    lg.run(generations=2)  # nobody has been outside the mix at the start of three generations yet
    assert all(
        networks(lg.registry, players) == networks(lg.registry, players, activeOnly=False) for players in POPULATIONS
    )


def test_pruning_never_drops_a_bot_the_latest_main_or_either_exploiters_latest_snapshot(tmp_path):
    lg = newLeague(tmp_path, score=byStrength(laterChampionsAreStronger), maxNetworks=0, pruneAfter=1)
    lg.run(generations=4)
    r = lg.registry
    for players in POPULATIONS:
        kept = {present(r.players.latestChampion(players, role)).id for role in Role}
        active = {p.id for p in networks(r, players)}
        assert kept <= active and len(active) < len(networks(r, players, activeOnly=False))  # some were pruned
        assert [p.name for p in r.players.all(players) if p.kind == PlayerKind.bot] == POOLS[players]
