"""Pruning: the pure rule (pruning.pruned) and the league's use of it."""

import pytest

from packages.train.tests.league.helpers import (
    POOLS,
    addChampion,
    byStrength,
    laterChampionsAreStronger,
    networks,
    newLeague,
    startMixes,
    transientPlayers,
)
from whitechapel.core.testing.present import present
from whitechapel.toy.toy_side import ToySide
from whitechapel.train.league.equilibrium import Equilibrium
from whitechapel.train.league.mixes import MIN_WEIGHT
from whitechapel.train.league.models import PlayerKind, Role
from whitechapel.train.league.pruning import pruned
from whitechapel.train.league.side_equilibrium import SideEquilibrium


def test_pruned_are_the_lowest_rated_of_the_networks_settled_outside_the_mix():
    a, b, c, d = networks = transientPlayers(ToySide.runner, 4, firstId=1)
    weights = {a.id: 0.0, b.id: 0.0, c.id: 0.0, d.id: 1.0}  # d is in the mix now
    ratings = {a.id: 0.5, b.id: 0.1, c.id: 0.3, d.id: 0.9}
    out = {p.id: 0.0 for p in networks}
    assert pruned(networks, set(), SideEquilibrium(weights, ratings), [out, out], maxNetworks=2) == [b, c]
    assert pruned(networks, set(), SideEquilibrium(weights, ratings), [out], maxNetworks=1) == [b, c, a]
    assert pruned(networks, {b.id}, SideEquilibrium(weights, ratings), [out], maxNetworks=2) == [
        c,
        a,
    ]  # protected: never
    assert pruned(networks, set(), SideEquilibrium(weights, ratings), [out], maxNetworks=4) == []


def test_pruned_networks_were_outside_the_mix_at_the_start_of_every_recent_generation():
    a, b, c = networks = transientPlayers(ToySide.chaser, 3, firstId=1)
    now = {a.id: 0.0, b.id: 0.0, c.id: MIN_WEIGHT / 2}  # below MIN_WEIGHT counts as outside
    ratings = {a.id: 0.1, b.id: 0.2, c.id: 0.3}
    earlier = {a.id: 0.0, b.id: 0.3, c.id: 0.0}  # b was in the mix a generation ago
    newcomer = {a.id: 0.0, b.id: 0.0}  # c wasn't in the population yet: not settled out
    assert pruned(networks, set(), SideEquilibrium(now, ratings), [newcomer, earlier], maxNetworks=0) == [a]
    assert pruned(networks, set(), SideEquilibrium(now, ratings), [], maxNetworks=0) == [
        a,
        b,
        c,
    ]  # no history to wait for


def test_pruning_lets_a_side_exceed_max_networks_only_by_networks_not_yet_settled_out(tmp_path):
    lg = newLeague(tmp_path, score=byStrength(laterChampionsAreStronger), maxNetworks=3, pruneAfter=2)
    for generation in range(1, 8):
        lg.run(generations=1)
        r = lg.registry
        for side in ToySide:
            active = [p.id for p in networks(r, side)]
            for role in Role:  # each role's latest snapshot stays
                latest = r.latestChampion(side, role)
                assert latest is None or latest.id in active
            assert [p.name for p in r.players(side) if p.kind == PlayerKind.bot] == POOLS[side]
            # beyond the three kept, only the last two generations' snapshots: not settled out yet
            recent = [p for p in networks(r, side) if present(p.generation) > generation - 2]
            assert len(active) <= 3 + len(recent)
    assert all(
        len(networks(lg.registry, side, activeOnly=False)) > len(networks(lg.registry, side)) for side in ToySide
    )


def test_pruning_drops_only_networks_settled_outside_the_mix_lowest_rated_first(tmp_path, caplog):
    lg = newLeague(tmp_path, maxNetworks=2, pruneAfter=3)
    r = lg.registry
    latest = addChampion(r, ToySide.runner, "latest")
    bot = r.addPlayer(ToySide.runner, PlayerKind.bot, "greedy")
    inLow = r.addPlayer(ToySide.runner, PlayerKind.network, "in-low", path="in-low.pt", role=Role.main)
    inHigh = r.addPlayer(ToySide.runner, PlayerKind.network, "in-high", path="in-high.pt", role=Role.main)
    outHigh = r.addPlayer(ToySide.runner, PlayerKind.network, "out-high", path="out-high.pt", role=Role.main)
    outLow = r.addPlayer(ToySide.runner, PlayerKind.network, "out-low", path="out-low.pt", role=Role.main)
    lately = r.addPlayer(ToySide.runner, PlayerKind.network, "lately-in", path="lately-in.pt", role=Role.main)
    newcomer = r.addPlayer(ToySide.runner, PlayerKind.network, "newcomer", path="newcomer.pt", role=Role.main)
    old = {bot.id: 0.5, inLow.id: 0.3, inHigh.id: 0.2, outHigh.id: 0.0, outLow.id: 0.0, latest.id: 0.0}
    generation = startMixes(
        r,
        [
            {**old, lately.id: 0.0},
            {**old, lately.id: 0.1},  # in the mix two generations ago
            {**old, lately.id: 0.0, newcomer.id: 0.0},
        ],
    )  # out, but only for one generation
    everyone = [bot, inLow, inHigh, outHigh, outLow, lately, newcomer, latest]
    weights = {**old, lately.id: 0.0, newcomer.id: MIN_WEIGHT / 2}
    ratings = {
        bot.id: 0.05,
        inLow.id: 0.2,
        inHigh.id: 0.6,
        outHigh.id: 0.9,
        outLow.id: 0.1,
        lately.id: 0.0,
        newcomer.id: 0.0,
        latest.id: 0.0,
    }
    equilibrium = Equilibrium(
        weights={ToySide.runner: weights, ToySide.chaser: {}},
        ratings={ToySide.runner: ratings, ToySide.chaser: {}},
        value=0.5,
    )
    assert set(weights) == {p.id for p in everyone}
    lg.population.prune(ToySide.runner, equilibrium, generation.id)
    assert [p.name for p in networks(r, ToySide.runner)] == ["latest", "in-low", "in-high", "lately-in", "newcomer"]
    assert r.player(bot.id).active  # bots are never pruned
    retired = [line for line in caplog.messages if "pruned" in line]
    assert [line.split()[1] for line in retired] == ["out-low", "out-high"]  # lowest rated first


def test_pruning_never_drops_the_latest_main_or_the_current_exploiter(tmp_path):
    lg = newLeague(tmp_path, maxNetworks=0, pruneAfter=1)
    r = lg.registry
    oldMain = addChampion(r, ToySide.runner, "main-1")
    oldExploiter = addChampion(r, ToySide.runner, "exploiter-2", role=Role.exploiter)
    main = addChampion(r, ToySide.runner, "main-3", parent=oldMain)
    exploiter = addChampion(r, ToySide.runner, "exploiter-4", role=Role.exploiter)  # restarted from scratch
    chaserExploiter = addChampion(r, ToySide.chaser, "chaser-exploiter-5", role=Role.exploiter)
    # all four settled outside the mix, the protected two rated lowest: they'd go first
    outside = {p.id: 0.0 for p in (oldMain, oldExploiter, main, exploiter)}
    generation = startMixes(r, [{**outside, chaserExploiter.id: 1.0}])
    equilibrium = Equilibrium(
        weights={ToySide.runner: outside, ToySide.chaser: {chaserExploiter.id: 1.0}},
        ratings={
            ToySide.runner: {oldMain.id: 0.9, oldExploiter.id: 0.8, main.id: 0.0, exploiter.id: 0.0},
            ToySide.chaser: {chaserExploiter.id: 0.5},
        },
        value=0.5,
    )
    lg.population.prune(ToySide.runner, equilibrium, generation.id)
    assert [p.name for p in networks(r, ToySide.runner)] == ["main-3", "exploiter-4"]
    assert r.player(chaserExploiter.id).active  # the other side is left alone


def test_pruning_counts_only_networks(tmp_path):
    lg = newLeague(tmp_path, maxNetworks=2, pruneAfter=1)
    r = lg.registry
    bots = [r.addPlayer(ToySide.chaser, PlayerKind.bot, name) for name in POOLS[ToySide.chaser]]
    first = r.addPlayer(ToySide.chaser, PlayerKind.network, "first", path="first.pt", role=Role.main)
    latest = addChampion(r, ToySide.chaser, "latest")
    runner = r.addPlayer(ToySide.runner, PlayerKind.network, "runner", path="runner.pt")
    everyone = bots + [first, latest]
    generation = startMixes(r, [{**{p.id: 0.0 for p in everyone}, runner.id: 1.0}])
    equilibrium = Equilibrium(
        weights={ToySide.chaser: {p.id: 0.0 for p in everyone}, ToySide.runner: {runner.id: 1.0}},
        ratings={ToySide.chaser: {p.id: 0.0 for p in everyone}, ToySide.runner: {runner.id: 0.5}},
        value=0.5,
    )
    lg.population.prune(ToySide.chaser, equilibrium, generation.id)
    assert len(r.players(ToySide.chaser)) == 5  # two networks and three bots: nothing to prune
    lg.config.maxNetworks = 1
    lg.population.prune(ToySide.chaser, equilibrium, generation.id)
    assert [p.name for p in r.players(ToySide.chaser)] == POOLS[ToySide.chaser] + ["latest"]
    assert r.player(runner.id).active  # the other side is left alone


def test_each_generation_records_the_mix_it_starts_from(tmp_path):
    lg = newLeague(tmp_path, score=byStrength(laterChampionsAreStronger))
    lg.run(generations=2)
    r = lg.registry
    for g in (1, 2):
        mix = r.startMix(g)
        before = [p for p in r.players(activeOnly=False) if p.generation is None or p.generation < g]
        assert set(mix) == {p.id for p in before}  # everyone in the population, zero weights included
        for side in ToySide:
            assert sum(mix[p.id] for p in before if p.side == side) == pytest.approx(1.0)
    assert lg.population.startMix(r.openGeneration().id) == r.startMix(
        3
    )  # recorded once: a resumed generation reuses it


def test_a_young_league_prunes_nothing(tmp_path):
    lg = newLeague(tmp_path, score=byStrength(laterChampionsAreStronger), maxNetworks=0, pruneAfter=3)
    lg.run(generations=2)  # nobody has been outside the mix at the start of three generations yet
    assert all(networks(lg.registry, side) == networks(lg.registry, side, activeOnly=False) for side in ToySide)


def test_pruning_never_drops_a_bot_the_latest_main_or_either_exploiters_latest_snapshot(tmp_path):
    lg = newLeague(tmp_path, score=byStrength(laterChampionsAreStronger), maxNetworks=0, pruneAfter=1)
    lg.run(generations=4)
    r = lg.registry
    for side in ToySide:
        kept = {present(r.latestChampion(side, role)).id for role in Role}
        active = {p.id for p in networks(r, side)}
        assert kept <= active and len(active) < len(networks(r, side, activeOnly=False))  # some were pruned
        assert [p.name for p in r.players(side) if p.kind == PlayerKind.bot] == POOLS[side]
