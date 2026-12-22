"""A generation: the mains, the main exploiters, the league exploiters, their
runs, verdicts and snapshots (League.generation, doc/rl-review.md R6.3)."""

from typing import Any

import pytest
import torch

from packages.train.tests.league.fakes import FakeTrainer
from packages.train.tests.league.helpers import (
    GAME,
    POPULATIONS,
    baseOf,
    budgets,
    byStrength,
    callsOf,
    champions,
    evenScore,
    exploitersBeatTheMains,
    isMain,
    isNetwork,
    laterChampionsAreStronger,
    membersOf,
    mixOf,
    networks,
    networkVsBots,
    newLeague,
    onlyShares,
    penniesScore,
    saveCheckpoint,
    seatsOf,
    solveNow,
    tableNow,
    weightsNow,
)
from whitechapel.agents.paths import portable
from whitechapel.core.population import Population, population
from whitechapel.core.testing.present import present
from whitechapel.toy.toy import CHASERS, RUNNERS
from whitechapel.train.league import match_seeds
from whitechapel.train.league.meta_game import MetaGame
from whitechapel.train.league.mixes import MIN_WEIGHT, mainMix, verificationWeights
from whitechapel.train.league.models import PlayerKind, Role
from whitechapel.train.league.progress import pool, strengthPoints
from whitechapel.train.league.registry import Registry
from whitechapel.train.ppo_config import PPOConfig

ROLES_IN_ORDER = [Role.main, Role.exploiter, Role.leagueExploiter]


def test_a_generation_trains_the_mains_then_the_main_exploiters_then_the_league_exploiters_runners_first(tmp_path):
    lg = newLeague(tmp_path, name="order")
    lg.run(generations=1)
    calls = lg.fakeTrainer.calls
    assert [(c.generation, c.population, c.role) for c in calls] == [
        (1, players, role) for role in ROLES_IN_ORDER for players in POPULATIONS
    ]
    assert [seatsOf(c.mix) for c in calls] == [set(CHASERS.seats), set(RUNNERS.seats)] * 3
    assert [c.runPrefix for c in calls] == [
        f"league-order-g1{suffix}" for suffix in ("", "-exploiter", "-league-exploiter") for _ in POPULATIONS
    ]


def test_without_exploiters_a_generation_trains_only_the_mains(tmp_path):
    lg = newLeague(tmp_path, mainExploiters=False, leagueExploiters=False)
    lg.run(generations=2)
    r = lg.registry
    assert [(c.generation, c.population, c.role) for c in lg.fakeTrainer.calls] == [
        (g, players, Role.main) for g in (1, 2) for players in POPULATIONS
    ]
    assert {p.role for players in POPULATIONS for p in r.players.all(players) if p.kind == PlayerKind.network} == {
        Role.main
    }
    assert all(
        r.players.latestChampion(players, role) is None for players in POPULATIONS for role in ROLES_IN_ORDER[1:]
    )


@pytest.mark.parametrize(
    ("option", "kept"), [("mainExploiters", Role.leagueExploiter), ("leagueExploiters", Role.exploiter)]
)
def test_either_kind_of_exploiter_can_be_left_out(tmp_path, option, kept):
    without: dict[str, Any] = {option: False}
    lg = newLeague(tmp_path, **without)
    lg.run(generations=1)
    assert {c.role for c in lg.fakeTrainer.calls} == {Role.main, kept}


def test_each_population_has_its_own_budgets_and_a_budget_of_zero_freezes_a_population(tmp_path):
    # the runners' runs train nothing (their weights never change), and the league goes on as usual
    tables: dict[str, Any] = {
        "mainBudgets": {RUNNERS.name: 0, CHASERS.name: 300},
        "exploiterBudgets": {RUNNERS.name: 0, CHASERS.name: 100},
    }
    lg = newLeague(tmp_path, **tables)
    lg.run(generations=2)
    calls = lg.fakeTrainer.calls
    assert [(c.generation, c.population, c.role) for c in calls] == [
        (g, players, role) for g in (1, 2) for role in ROLES_IN_ORDER for players in POPULATIONS
    ]
    budgets = {(c.population, c.role): c.config.decisions for c in calls}
    assert budgets == {
        **{(RUNNERS, role): 0 for role in ROLES_IN_ORDER},
        (CHASERS, Role.main): 300,
        (CHASERS, Role.exploiter): 100,
        (CHASERS, Role.leagueExploiter): 100,
    }
    assert {p.population for p in champions(lg.registry, 2) if p.role == Role.main} == {RUNNERS.name, CHASERS.name}


# ---------- the main ----------


def test_with_only_the_nash_share_a_main_trains_against_its_opponents_equilibrium_mix(tmp_path, caplog):
    lg = newLeague(tmp_path, **onlyShares(nash=1.0))
    lg.run(generations=1)
    runnerCall, chaserCall = callsOf(lg.fakeTrainer, Role.main)
    # the pennies equilibrium of the bots; the tracker, without weight, is left out
    assert membersOf(runnerCall.mix) == ["greedy", "random"]
    assert runnerCall.mix.weights == pytest.approx([0.7, 0.3])
    assert membersOf(chaserCall.mix) == ["greedy", "random"]
    assert chaserCall.mix.weights == pytest.approx([0.4, 0.6])
    assert any("against greedy 70%, random 30%" in line for line in caplog.messages)


def test_in_the_first_generation_a_main_has_only_the_nash_mix(tmp_path):
    """No main of its opponents yet (self-play) and none of its own (verification): the Nash share is all."""
    lg = newLeague(tmp_path)
    lg.run(generations=1)
    runnerCall, chaserCall = callsOf(lg.fakeTrainer, Role.main)
    assert mixOf(runnerCall) == pytest.approx({"greedy": 0.7, "random": 0.3})
    assert mixOf(chaserCall) == pytest.approx({"greedy": 0.4, "random": 0.6})


def test_a_mains_nash_share_is_the_equilibrium_from_the_start_of_the_generation(tmp_path):
    """The chaser main trains against the same runner mix as before the runner's main
    trained; in every generation the mix holds exactly the opponents with weight."""
    lg = newLeague(tmp_path, score=byStrength(laterChampionsAreStronger), **onlyShares(nash=1.0))
    lg.bootstrap()
    for generation in (1, 2, 3):
        startWeights = {players: weightsNow(lg.registry, players) for players in POPULATIONS}
        lg.run(generations=1)
        for call in callsOf(lg.fakeTrainer, Role.main)[-2:]:
            opponents = startWeights[call.population.opponents(GAME)]
            expected = {spec: w for spec, w in opponents.items() if w > MIN_WEIGHT}
            assert call.generation == generation
            assert mixOf(call) == pytest.approx(expected)


def test_later_a_mains_mix_adds_self_play_against_the_other_main_and_verification(tmp_path):
    """Generation 2: 35% the other population's generation-1 main, 50% the start mix,
    15% the past mains and main exploiters this main does worse against than its rating."""
    lg = newLeague(tmp_path, score=byStrength(laterChampionsAreStronger), exploitGap=0.0)  # exploiters join
    lg.run(generations=1)
    r = lg.registry
    start = {players: {p.id: p.weight for p in r.players.all(players)} for players in POPULATIONS}
    table = tableNow(r)
    expected = {}
    for players in POPULATIONS:
        opponents = players.opponents(GAME)
        main, otherMain = present(r.players.latestChampion(players)), present(r.players.latestChampion(opponents))
        past = [o for o in r.players.all(opponents) if o.role == Role.exploiter]  # the other main is self-play
        rates = {o.id: table.winRate(main, o) for o in past}
        weights = mainMix(otherMain.id, start[opponents], verificationWeights(main.rating, rates), lg.config)
        expected[players] = {r.players.player(i).spec: w for i, w in weights.items() if w > MIN_WEIGHT}
        assert weights[otherMain.id] >= 0.35
    lg.run(generations=1)
    for call in callsOf(lg.fakeTrainer, Role.main)[-2:]:
        assert call.generation == 2
        assert mixOf(call) == pytest.approx(expected[call.population])


def test_the_first_generations_learners_all_start_from_the_base_networks(tmp_path):
    lg = newLeague(tmp_path)
    lg.run(generations=1)
    r = lg.registry
    assert len(lg.fakeTrainer.calls) == 6
    for call in lg.fakeTrainer.calls:
        assert call.config.init == baseOf(tmp_path, call.population)
        response = present(r.generations.response(1, call.population, call.role))
        assert (response.parentId, response.init) == (None, baseOf(tmp_path, call.population))
    bases = {baseOf(tmp_path, players) for players in POPULATIONS}
    assert all(p.path not in bases for p in r.players.all(activeOnly=False))  # the base isn't a player


def test_a_league_without_base_networks_refuses_to_run(tmp_path):
    lg = newLeague(tmp_path, bases={RUNNERS.name: None})
    with pytest.raises(ValueError, match="warm-up's networks"):
        lg.run(generations=1)


def test_later_generations_mains_continue_from_the_populations_latest_main(tmp_path):
    lg = newLeague(tmp_path)
    lg.run(generations=3)
    r = lg.registry
    for call in callsOf(lg.fakeTrainer, Role.main)[2:]:
        previous = r.players.player(
            present(present(r.generations.response(call.generation - 1, call.population, Role.main)).championId)
        )
        assert previous.role == Role.main
        assert call.config.init == previous.path
        response = present(r.generations.response(call.generation, call.population, Role.main))
        assert (response.parentId, response.init) == (previous.id, previous.path)
        assert r.players.player(present(response.championId)).parentId == previous.id


def test_the_base_networks_shape_is_the_leagues(tmp_path):
    base = saveCheckpoint(tmp_path / "warmup" / "runner.pt", RUNNERS, hidden=8, layers=1)
    lg = newLeague(tmp_path, bases={RUNNERS.name: str(base)})
    lg.run(generations=1)
    for role in ROLES_IN_ORDER:
        run = present(lg.registry.generations.response(1, RUNNERS, role))
        assert torch.load(present(run.path))["layers"] == 1  # the fake run copies its start


def test_the_trainer_gets_the_league_training_args(tmp_path):
    lg = newLeague(tmp_path, name="args", **budgets(4000, 3000), epoch=5000, envs=3, trainEval=4, seed=40)
    lg.run(generations=2)
    # seed + 6 * generation, + 2 per role (main, main exploiter, league exploiter), + 1 for the chasers
    calls = lg.fakeTrainer.calls
    assert len(calls) == 12
    against = {Role.main: "league-mix", Role.exploiter: "main", Role.leagueExploiter: "nash-mix"}
    for call in calls:
        c = call.config
        assert c.population == call.population and c.episode == GAME.episodes[-1]
        assert c.opponentLabel == against[call.role]
        assert c.fullBudget  # a run trains for the whole budget
        budget = 4000 if call.role == Role.main else 3000  # the main's own budget
        assert c.decisions == budget and c.epoch == min(5000, budget)
        assert c.envs == 3 and c.evalEpisodes == 4
        index = POPULATIONS.index(call.population)
        assert c.seed == 40 + 6 * call.generation + 2 * ROLES_IN_ORDER.index(call.role) + index
        assert c.init == present(lg.registry.generations.response(call.generation, call.population, call.role)).init
        assert c.network is None  # a run's network is its start checkpoint's
        assert call.runPrefix == f"league-args-g{call.generation}{call.role.runSuffix}"


def test_a_league_run_evaluates_only_at_its_start_and_end_by_default(tmp_path):
    lg = newLeague(tmp_path, **budgets(9000, 3000))
    lg.run(generations=1)
    assert {(call.role == Role.main, call.config.epoch) for call in lg.fakeTrainer.calls} == {
        (True, 9000),
        (False, 3000),
    }
    assert {call.config.evalEpisodes for call in lg.fakeTrainer.calls} == {100}


# ---------- the Nash mix's pairs ----------


def test_pairs_in_the_nash_mix_play_more_games_continuing_their_seeds(tmp_path):
    lg = newLeague(tmp_path, score=byStrength(laterChampionsAreStronger), evalGames=10, supportGames=30)
    lg.run(generations=1)
    r = lg.registry
    first = [m for m in r.matches.all() if m.games == 10]
    extra = [m for m in r.matches.all() if m.games != 10]
    # the support of the mix solved on the first matches alone
    support = MetaGame.of(r.players.all(RUNNERS), r.players.all(CHASERS), first).solve()
    inMix = {players: {i for i, w in support.of(players).weights.items() if w > MIN_WEIGHT} for players in POPULATIONS}
    assert {(m.firstId, m.secondId) for m in extra} == {(j, p) for j in inMix[RUNNERS] for p in inMix[CHASERS]}
    assert all(m.games == 20 and m.seed == match_seeds.matchSeed(m.firstId, m.secondId) + 10 for m in extra)

    lg.run(generations=1)  # pairs topped up once aren't again
    played: dict[tuple[int, int], int] = {}
    for m in lg.registry.matches.all():
        played[(m.firstId, m.secondId)] = played.get((m.firstId, m.secondId), 0) + m.games
    assert set(played.values()) <= {10, 30} and 30 in played.values()
    lg = newLeague(tmp_path / "small-epoch", **budgets(3000, 3000), epoch=1000)
    lg.run(generations=1)
    assert lg.fakeTrainer.calls[0].config.epoch == 1000
    assert all(call.config.ppo == PPOConfig() for call in lg.fakeTrainer.calls)
    # each population's runs take its own PPO settings: a long game wants larger batches than a short one
    chasers = PPOConfig(learningRate=1e-4, gaeLambda=0.99, collectSteps=4096, buffer=4096)
    perPopulation = newLeague(tmp_path / "per-population", **budgets(3000, 3000), ppo={CHASERS.name: chasers})
    perPopulation.run(generations=1)
    settings = {(call.config.population, call.config.ppo) for call in perPopulation.fakeTrainer.calls}
    assert settings == {(CHASERS, chasers), (RUNNERS, PPOConfig())}


# ---------- the main exploiter ----------


def test_a_main_exploiter_trains_against_its_opponents_new_main(tmp_path, caplog):
    lg = newLeague(tmp_path, score=evenScore)  # even with the main from the start: no curriculum
    lg.run(generations=3)
    r = lg.registry
    exploiterCalls = callsOf(lg.fakeTrainer, Role.exploiter)
    assert [(c.generation, c.population) for c in exploiterCalls] == [(g, p) for g in (1, 2, 3) for p in POPULATIONS]
    for call in exploiterCalls:
        opponents = call.population.opponents(GAME)
        target = r.players.player(present(present(r.generations.response(call.generation, opponents)).championId))
        assert target.generation == call.generation  # the main that trained in this generation
        assert seatsOf(call.mix) == set(opponents.seats)
        assert mixOf(call) == pytest.approx({target.spec: 1.0})
        verdict = present(
            r.generations.verdict(present(r.generations.response(call.generation, call.population, Role.exploiter)).id)
        )
        assert verdict.curriculum is False and verdict.joins is not None
        assert any(
            f"{call.population.name} main exploiter" in line and f"against {target.name} 100%" in line
            for line in caplog.messages
        )


def test_a_main_exploiter_probes_and_checks_against_the_main_relative_to_its_populations_mix(tmp_path, caplog):
    lg = newLeague(tmp_path, score=exploitersBeatTheMains)
    lg.run(generations=1)
    r = lg.registry
    for players in POPULATIONS:
        verdict = present(r.generations.verdict(present(r.generations.response(1, players, Role.exploiter)).id))
        target = present(r.players.latestChampion(players.opponents(GAME)))
        start = r.generations.startMix(1)
        own = {p.id: start[p.id] for p in r.players.all(players) if start.get(p.id, 0.0) > MIN_WEIGHT}
        table = tableNow(r)
        assert verdict.mixRate == pytest.approx(
            sum(w * table.winRate(r.players.player(i), target) for i, w in own.items())
        )
        assert verdict.probeRate == pytest.approx(0.5)  # the base network: even against the main
        assert verdict.checkRate == pytest.approx(0.9)  # its run's end: beats the main
        assert verdict.exploited and verdict.joins and verdict.resets
        assert any(
            f"{players.name} main exploiter check: 90%" in line and "exploited it" in line for line in caplog.messages
        )


def test_a_main_exploiter_that_exploited_the_main_joins_and_resets_to_the_base_network(tmp_path):
    lg = newLeague(tmp_path, score=exploitersBeatTheMains)
    lg.run(generations=2)
    r = lg.registry
    for players in POPULATIONS:
        runs = r.generations.responses(players, Role.exploiter)
        assert all(run.championId is not None for run in runs)  # both joined
        assert [(run.init, run.parentId) for run in runs] == [(baseOf(tmp_path, players), None)] * 2


def test_a_main_exploiter_continues_until_its_timeout_then_joins_and_resets(tmp_path, caplog):
    lg = newLeague(tmp_path, score=evenScore)  # never exploits a main
    lg.run(generations=5)
    r = lg.registry
    for players in POPULATIONS:
        runs = r.generations.responses(players, Role.exploiter)
        base = baseOf(tmp_path, players)
        assert [run.init for run in runs] == [base, runs[0].path, base, runs[2].path, base]
        assert all(run.parentId is None for run in runs)  # never continued from a snapshot that joined
        assert [run.championId is not None for run in runs] == [False, True, False, True, False]
        verdicts = [present(r.generations.verdict(run.id)) for run in runs]
        assert [v.exploited for v in verdicts] == [False] * 5
        assert [(v.joins, v.resets) for v in verdicts] == [(False, False), (True, True)] * 2 + [(False, False)]
    assert any("main exploiter check: 50%" in line and "timed out" in line for line in caplog.messages)


def baseRunnerStrugglesAgainstMains(runner: str, chaser: str) -> float:
    """The base runner never beats a chaser main but beats any other chaser network
    half the time; networks beat bots 60%, bots beat networks 30%."""
    if runner.endswith("base/player.runner.pt") and isNetwork(chaser):
        return 0.0 if isMain(chaser) else 0.5
    if isNetwork(runner) and isNetwork(chaser):
        return 0.5
    if isNetwork(runner):
        return 0.6
    if isNetwork(chaser):
        return 0.3
    return penniesScore(runner, chaser)


def test_a_struggling_main_exploiter_plays_half_its_games_against_past_mains_it_can_beat(tmp_path, caplog):
    imported = saveCheckpoint(tmp_path / "seeds" / "old-chaser" / "best.pt", CHASERS)
    lg = newLeague(tmp_path, score=baseRunnerStrugglesAgainstMains, imports=[str(imported)])
    lg.run(generations=1)
    r = lg.registry
    call = callsOf(lg.fakeTrainer, Role.exploiter)[0]
    assert call.population == RUNNERS
    target, old = (
        present(r.players.latestChampion(CHASERS)),
        next(p for p in r.players.all(CHASERS) if p.role is None and p.kind == PlayerKind.network),
    )
    assert mixOf(call) == pytest.approx({target.spec: 0.5, old.spec: 0.5})  # an import counts as a past main
    verdict = present(r.generations.verdict(present(r.generations.response(1, RUNNERS, Role.exploiter)).id))
    assert verdict.probeRate == 0.0 and verdict.curriculum
    probed = "player.runner main exploiter probe: 0%"
    assert any(probed in line and "with a curriculum" in line for line in caplog.messages)


def test_a_struggling_main_exploiter_with_no_past_mains_plays_only_the_main(tmp_path):
    lg = newLeague(tmp_path, score=baseRunnerStrugglesAgainstMains)
    lg.run(generations=1)
    call = callsOf(lg.fakeTrainer, Role.exploiter)[0]
    assert mixOf(call) == pytest.approx({present(lg.registry.players.latestChampion(CHASERS)).spec: 1.0})


# ---------- the league exploiter ----------


def test_a_league_exploiter_trains_against_its_opponents_start_mix_and_joins_every_run(tmp_path):
    lg = newLeague(tmp_path, score=byStrength(laterChampionsAreStronger))
    lg.bootstrap()
    for generation in (1, 2):
        start = {players: weightsNow(lg.registry, players) for players in POPULATIONS}
        lg.run(generations=1)
        for call in callsOf(lg.fakeTrainer, Role.leagueExploiter)[-2:]:
            opponents = start[call.population.opponents(GAME)]
            expected = {spec: w for spec, w in opponents.items() if w > MIN_WEIGHT}
            assert call.generation == generation and mixOf(call) == pytest.approx(expected)
            assert (
                present(lg.registry.generations.response(generation, call.population, Role.leagueExploiter)).championId
                is not None
            )


@pytest.mark.parametrize("chance", [0.0, 1.0])
def test_a_league_exploiter_resets_by_its_chance(tmp_path, chance):
    lg = newLeague(tmp_path, leagueResetChance=chance)
    lg.run(generations=3)
    r = lg.registry
    for players in POPULATIONS:
        runs = r.generations.responses(players, Role.leagueExploiter)
        if chance == 1.0:
            assert [(run.init, run.parentId) for run in runs] == [(baseOf(tmp_path, players), None)] * 3
        else:  # it continues from its own snapshot
            assert [run.parentId for run in runs] == [None, runs[0].championId, runs[1].championId]
            assert [run.init for run in runs[1:]] == [runs[0].path, runs[1].path]
        assert [present(r.generations.verdict(run.id)).resets for run in runs] == [chance == 1.0] * 3


def test_a_league_exploiters_reset_draws_are_seeded_and_recorded(tmp_path):
    draws = []
    for name in ("a", "b"):
        lg = newLeague(tmp_path / name, seed=7)
        lg.run(generations=6)
        draws.append(
            [
                present(lg.registry.generations.verdict(run.id)).resets
                for run in lg.registry.generations.responses(role=Role.leagueExploiter)
            ]
        )
    assert draws[0] == draws[1] and True in draws[0] and False in draws[0]


# ---------- joining ----------


def test_the_snapshots_join_with_their_role_and_play_every_opponent(tmp_path, caplog):
    lg = newLeague(tmp_path, name="join", evalGames=6, score=exploitersBeatTheMains)
    lg.bootstrap()
    r = lg.registry
    before = {(m.firstId, m.secondId) for m in r.matches.all()}
    seen = r.matches.all()[-1].id
    lg.run(generations=1)
    snapshots = {(population(GAME, p.population), present(p.role)): p for p in champions(r, 1)}
    assert len(champions(r, 1)) == 6 and set(snapshots) == {(p, role) for p in POPULATIONS for role in Role}
    for (players, role), snapshot in snapshots.items():
        assert (snapshot.kind, snapshot.name) == (PlayerKind.network, f"league-join-g1{role.runSuffix}-{players.name}")
        # the end of the run, in the league's runs/
        assert snapshot.path == portable(tmp_path / "league" / "runs" / snapshot.name / "last.pt")
        assert present(r.generations.response(1, players, role)).championId == snapshot.id
        assert snapshot.games == 6 * len(r.players.all(players.opponents(GAME)))
        assert f"generation 1: {players.name} {role.value} {snapshot.name} joins" in caplog.messages
    assert all(p.role is None for p in r.players.all() if p.kind == PlayerKind.bot)
    new = [(m.firstId, m.secondId) for m in (m for m in r.matches.all() if m.id > seen)]
    allPairs = {(j.id, p.id) for j in r.players.all(RUNNERS) for p in r.players.all(CHASERS)}
    assert sorted(new) == sorted(allPairs - before)  # every new pair once; probes and checks aren't table matches
    assert all(m.games == 6 for m in (m for m in r.matches.all() if m.id > seen))


def test_a_generation_stores_ratings_weights_and_its_value(tmp_path, caplog):
    lg = newLeague(
        tmp_path,
        score=byStrength(laterChampionsAreStronger),
        trainer=FakeTrainer(tmp_path / "runs", rate=0.75, randomRate=0.25),
    )
    lg.run(generations=2)
    r = lg.registry
    equilibrium = solveNow(r)
    for players in POPULATIONS:
        for p in r.players.all(players):
            assert p.rating == pytest.approx(equilibrium.of(players).ratings[p.id])
            assert p.weight == pytest.approx(equilibrium.of(players).weights[p.id])
        assert sum(p.weight for p in r.players.all(players)) == pytest.approx(1.0)
    generations = r.generations.all()
    assert [g.id for g in generations] == [1, 2] and all(g.finished is not None for g in generations)
    assert generations[-1].value == pytest.approx(equilibrium.value)
    assert len(r.generations.responses()) == 12 and all(
        (b.lastRate, b.randomRate) == (0.75, 0.25) for b in r.generations.responses()
    )
    assert any("generation 2 done: player.runner's equilibrium win rate" in line for line in caplog.messages)


def test_the_mains_play_their_fixed_pool_on_more_games_and_the_exploiters_dont(tmp_path):
    lg = newLeague(tmp_path, score=networkVsBots, evalGames=10, poolGames=40)
    lg.run(generations=2)
    r = lg.registry
    played = _gamesPlayed(r)
    for players in POPULATIONS:
        for player in networks(r, players):
            games = [played[pair] for pair in _poolPairs(r, players, player.id)]
            assert games == [40 if player.role == Role.main else 10] * len(games)
    extra = [m for m in r.matches.all() if m.games == 30]
    assert extra and all(m.seed == match_seeds.matchSeed(m.firstId, m.secondId) + 10 for m in extra)
    # strength: the mains' 95% bands are about half as wide as the exploiters'
    points = strengthPoints(GAME, r, RUNNERS)
    main = next(p for p in points if p.role == Role.main)
    exploiter = next(p for p in points if p.role != Role.main)
    assert main.interval[1] - main.interval[0] < 0.6 * (exploiter.interval[1] - exploiter.interval[0])


def _poolPairs(r: Registry, players: Population, playerId: int) -> list[tuple[int, int]]:
    """The player's pairs with its fixed pool, the runner first."""
    if players == RUNNERS:
        return [(playerId, opponent.id) for opponent in pool(GAME, r, players)]
    return [(opponent.id, playerId) for opponent in pool(GAME, r, players)]


def _gamesPlayed(r: Registry) -> dict[tuple[int, int], int]:
    """The games each pair played, over all its matches."""
    played: dict[tuple[int, int], int] = {}
    for m in r.matches.all():
        played[(m.firstId, m.secondId)] = played.get((m.firstId, m.secondId), 0) + m.games
    return played
