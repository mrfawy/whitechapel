"""A generation: the mains, the main exploiters, the league exploiters, their
runs, verdicts and snapshots (League.generation)."""

from dataclasses import replace
from typing import Any

import pytest
import torch

from packages.train.tests.league.fakes import FakeTrainer
from packages.train.tests.league.helpers import (
    GAME,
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
    mixOf,
    networks,
    networkVsBots,
    newLeague,
    onlyShares,
    penniesScore,
    saveCheckpoint,
    solveNow,
)
from thoth.agents.checkpoint import Checkpoint
from thoth.agents.paths import checkpointPath, portable
from thoth.core.testing.present import present
from thoth.train.auxiliary_config import AuxiliaryConfig
from thoth.train.league import match_seeds
from thoth.train.league.match_totals import MatchTotals
from thoth.train.league.meta_game import MetaGame
from thoth.train.league.mixes import MIN_WEIGHT, cappedWeights, hardWeights, mainMix, verificationWeights
from thoth.train.league.models import PlayerKind, Role
from thoth.train.league.progress import pool, strengthPoints
from thoth.train.league.registry import Registry
from thoth.train.objective import Objective
from thoth.train.ppo_config import PPOConfig
from thoth.train.ppo_schedule import PPOSchedule
from toychase.toy_side import ToySide

ROLES_IN_ORDER = [Role.main, Role.exploiter, Role.leagueExploiter]


def test_a_generation_trains_the_mains_then_the_main_exploiters_then_the_league_exploiters_runner_first(tmp_path):
    lg = newLeague(tmp_path, name="order")
    lg.run(generations=1)
    calls = lg.fakeTrainer.calls
    assert [(c.generation, c.side, c.role) for c in calls] == [
        (1, side, role) for role in ROLES_IN_ORDER for side in ToySide
    ]
    assert [c.runLabel for c in calls] == [
        f"league-order-g1{suffix}" for suffix in ("", "-exploiter", "-league-exploiter") for _ in ToySide
    ]


def test_without_exploiters_a_generation_trains_only_the_mains(tmp_path):
    lg = newLeague(tmp_path, mainExploiters=False, leagueExploiters=False)
    lg.run(generations=2)
    r = lg.registry
    assert [(c.generation, c.side, c.role) for c in lg.fakeTrainer.calls] == [
        (g, side, Role.main) for g in (1, 2) for side in ToySide
    ]
    assert {p.role for side in ToySide for p in r.population.players(side) if p.kind == PlayerKind.network} == {
        Role.main
    }
    assert all(r.population.latestChampion(side, role) is None for side in ToySide for role in ROLES_IN_ORDER[1:])


@pytest.mark.parametrize(
    ("option", "kept"), [("mainExploiters", Role.leagueExploiter), ("leagueExploiters", Role.exploiter)]
)
def test_either_kind_of_exploiter_can_be_left_out(tmp_path, option, kept):
    without: dict[str, Any] = {option: False}
    lg = newLeague(tmp_path, **without)
    lg.run(generations=1)
    assert {c.role for c in lg.fakeTrainer.calls} == {Role.main, kept}


def test_each_side_has_its_own_budgets_and_a_budget_of_zero_freezes_a_side(tmp_path):
    # the runner's runs train nothing (its weights never change), and the league goes on as usual
    sides: dict[str, Any] = {
        "mainBudgets": {"runner": 0, "chaser": 300},
        "exploiterBudgets": {"runner": 0, "chaser": 100},
    }
    lg = newLeague(tmp_path, **sides)
    lg.run(generations=2)
    calls = lg.fakeTrainer.calls
    assert [(c.generation, c.side, c.role) for c in calls] == [
        (g, side, role) for g in (1, 2) for role in ROLES_IN_ORDER for side in ToySide
    ]
    budgets = {(c.side, c.role): c.config.schedule.budget for c in calls}
    assert budgets == {
        **{(ToySide.runner, role): 0 for role in ROLES_IN_ORDER},
        (ToySide.chaser, Role.main): 300,
        (ToySide.chaser, Role.exploiter): 100,
        (ToySide.chaser, Role.leagueExploiter): 100,
    }
    assert {p.side for p in champions(lg.registry, 2) if p.role == Role.main} == {"runner", "chaser"}


# ---------- the main ----------


def test_in_the_first_generation_a_main_trains_against_every_opponent_alike(tmp_path, caplog):
    """No snapshot of its own yet: every pair is an even game, so PFSP weighs the
    other side's players alike, and with no main on the other side (self-play)
    and none of its own (verification) the PFSP share is all."""
    lg = newLeague(tmp_path)
    lg.bootstrap()
    start = {side: [p.spec for p in lg.registry.population.players(side)] for side in ToySide}
    lg.run(generations=1)
    for call in callsOf(lg.fakeTrainer, Role.main):
        specs = start[call.side.opponent]
        assert mixOf(call) == pytest.approx(dict.fromkeys(specs, 1 / len(specs)))
    assert any("against greedy 50%, random 50%" in line for line in caplog.messages)


def test_a_mains_pfsp_weighs_the_players_the_generation_started_with_by_how_hard_each_is(tmp_path):
    """From generation 2 the main's snapshot has played everyone: each opponent
    weighs (1 - x)² by its win rate x against it."""
    lg = newLeague(tmp_path, score=byStrength(laterChampionsAreStronger), **onlyShares(pfsp=1.0))
    lg.run(generations=1)
    for generation in (2, 3):
        expected = {side: pfspOf(lg.registry, side, Role.main, hardWeights) for side in ToySide}
        lg.run(generations=1)
        for call in callsOf(lg.fakeTrainer, Role.main)[-2:]:
            assert call.generation == generation
            assert mixOf(call) == pytest.approx(expected[call.side])


def test_a_league_exploiter_weighs_every_opponent_it_doesnt_mostly_beat_alike(tmp_path):
    lg = newLeague(tmp_path, score=byStrength(laterChampionsAreStronger), leagueResetChance=0.0)
    lg.run(generations=1)
    expected = {side: pfspOf(lg.registry, side, Role.leagueExploiter, cappedWeights) for side in ToySide}
    lg.run(generations=1)
    for call in callsOf(lg.fakeTrainer, Role.leagueExploiter)[-2:]:
        assert call.generation == 2
        assert mixOf(call) == pytest.approx(expected[call.side])


def pfspOf(registry: Registry, side: ToySide, role: Role, weighting) -> dict[str, float]:
    """The PFSP mix, by spec, of the side's latest snapshot in `role` over the
    other side's players now, by `weighting` of its win rates against them."""
    learner = present(registry.population.latestChampion(side, role))
    totals = MatchTotals(registry.matches.all())
    rivals = registry.population.players(side.opponent)
    weights = weighting({o.id: present(totals.rate(learner.id, o.id)) for o in rivals})
    total = sum(weights.values())
    return {registry.population.player(i).spec: w / total for i, w in weights.items() if w / total > MIN_WEIGHT}


def test_later_a_mains_mix_adds_self_play_against_the_other_main_and_verification(tmp_path):
    """Generation 2: 35% the other side's generation-1 main, 50% PFSP over the
    players the generation started with, 15% the past mains and main exploiters
    this main does worse against than its rating."""
    lg = newLeague(tmp_path, score=byStrength(laterChampionsAreStronger), exploitGap=0.0)  # exploiters join
    lg.run(generations=1)
    r = lg.registry
    table = MetaGame.of(r.population.players(ToySide.runner), r.population.players(ToySide.chaser), r.matches.all())
    expected = {}
    for side in ToySide:
        main, otherMain = (
            present(r.population.latestChampion(side)),
            present(r.population.latestChampion(side.opponent)),
        )
        past = [
            o for o in r.population.players(side.opponent) if o.role == Role.exploiter
        ]  # the other main is self-play
        rates = {o.id: table.winRate(main, o) for o in past}
        pfsp = hardWeights({o.id: table.winRate(main, o) for o in r.population.players(side.opponent)})
        weights = mainMix(otherMain.id, pfsp, verificationWeights(main.rating, rates), lg.config)
        expected[side] = {r.population.player(i).spec: w for i, w in weights.items() if w > MIN_WEIGHT}
        assert weights[otherMain.id] >= 0.35
    lg.run(generations=1)
    for call in callsOf(lg.fakeTrainer, Role.main)[-2:]:
        assert call.generation == 2
        assert mixOf(call) == pytest.approx(expected[call.side])


def test_the_first_generations_learners_all_start_from_the_base_networks(tmp_path):
    lg = newLeague(tmp_path)
    lg.run(generations=1)
    r = lg.registry
    assert len(lg.fakeTrainer.calls) == 6
    for call in lg.fakeTrainer.calls:
        assert call.config.start == baseOf(tmp_path, call.side)
        response = present(r.generations.response(1, call.side, call.role))
        assert (response.parentId, response.init) == (None, baseOf(tmp_path, call.side))
    assert all(
        p.path != baseOf(tmp_path, GAME.side(p.side)) for p in r.population.players(activeOnly=False)
    )  # the base isn't a player
    assert not (tmp_path / "league" / "plain-runner.pt").exists()


def test_later_generations_mains_continue_from_the_sides_latest_main(tmp_path):
    lg = newLeague(tmp_path)
    lg.run(generations=3)
    r = lg.registry
    for call in callsOf(lg.fakeTrainer, Role.main)[2:]:
        previous = r.population.player(
            present(present(r.generations.response(call.generation - 1, call.side, Role.main)).championId)
        )
        assert previous.role == Role.main
        assert call.config.start == previous.path
        response = present(r.generations.response(call.generation, call.side, Role.main))
        assert (response.parentId, response.init) == (previous.id, previous.path)
        assert r.population.player(present(response.championId)).parentId == previous.id


def test_the_base_networks_shape_is_the_leagues(tmp_path):
    base = saveCheckpoint(tmp_path / "warmup" / "runner.pt", ToySide.runner, hidden=8, layers=1)
    lg = newLeague(tmp_path, bases={"runner": str(base)})
    lg.run(generations=1)
    for role in ROLES_IN_ORDER:
        run = present(lg.registry.generations.response(1, ToySide.runner, role))
        assert torch.load(present(run.path))["layers"] == 1  # the fake run copies its start


def test_the_trainer_gets_the_league_training_args(tmp_path):
    schedules = {side.value: PPOSchedule(evalEvery=5000, patience=3) for side in ToySide}
    lg = newLeague(tmp_path, name="args", **budgets(4000, 3000), schedules=schedules, envs=3, trainEval=4, seed=40)
    lg.run(generations=2)
    # seed + 6 * generation, + 2 per role (main, main exploiter, league exploiter), + 1 for the chaser
    calls = lg.fakeTrainer.calls
    assert len(calls) == 12
    against = {Role.main: "league-mix", Role.exploiter: "main", Role.leagueExploiter: "league-mix"}
    for call in calls:
        c = call.config
        assert c.side == call.side and c.episode == GAME.episodes[-1]
        assert c.opponentLabel == against[call.role]
        budget = 4000 if call.role == Role.main else 3000  # the main's own budget
        # a run trains the role's budget by PPO, evaluated and stopped by its side's schedule
        assert c.schedule == PPOSchedule(budget=budget, evalEvery=5000, patience=3)
        assert c.objective == Objective.ppo and c.envs == 3 and c.evalGames == 4
        side = 0 if call.side == ToySide.runner else 1
        assert c.seed == 40 + 6 * call.generation + 2 * ROLES_IN_ORDER.index(call.role) + side
        assert c.start == present(lg.registry.generations.response(call.generation, call.side, call.role)).init
        assert c.network is None  # a run's network is its start checkpoint's
        assert call.runLabel == f"league-args-g{call.generation}{call.role.runSuffix}"


def test_a_league_run_takes_its_sides_schedule_and_its_roles_budget_by_default(tmp_path):
    lg = newLeague(tmp_path, **budgets(9000, 3000))
    lg.run(generations=1)
    spent = {(call.role == Role.main, call.config.schedule.budget) for call in lg.fakeTrainer.calls}
    assert spent == {(True, 9000), (False, 3000)}
    assert {replace(call.config.schedule, budget=0) for call in lg.fakeTrainer.calls} == {
        replace(PPOSchedule(), budget=0)
    }
    assert {call.config.evalGames for call in lg.fakeTrainer.calls} == {100}


# ---------- the Nash mix's pairs ----------


def test_pairs_in_the_nash_mix_play_more_games_continuing_their_seeds(tmp_path):
    lg = newLeague(tmp_path, score=byStrength(laterChampionsAreStronger), evalGames=10, supportGames=30)
    lg.run(generations=1)
    r = lg.registry
    first = [m for m in r.matches.all() if m.games == 10]
    extra = [m for m in r.matches.all() if m.games != 10]
    # the support of the mix solved on the first matches alone
    support = (
        MetaGame.of(r.population.players(ToySide.runner), r.population.players(ToySide.chaser), first).solve().weights
    )
    inMix = {side: {i for i, w in support[side].items() if w > MIN_WEIGHT} for side in ToySide}
    assert {(m.firstId, m.secondId) for m in extra} == {
        (j, p) for j in inMix[ToySide.runner] for p in inMix[ToySide.chaser]
    }
    assert all(m.games == 20 and m.seed == match_seeds.matchSeed(m.firstId, m.secondId) + 10 for m in extra)

    lg.run(generations=1)  # pairs topped up once aren't again
    played: dict[tuple[int, int], int] = {}
    for m in lg.registry.matches.all():
        played[(m.firstId, m.secondId)] = played.get((m.firstId, m.secondId), 0) + m.games
    assert set(played.values()) <= {10, 30} and 30 in played.values()


def test_each_sides_runs_take_its_own_schedule_and_ppo_settings(tmp_path):
    chaserEvery = {"chaser": PPOSchedule(evalEvery=1000)}
    lg = newLeague(tmp_path / "per-side-schedule", **budgets(3000, 3000), schedules=chaserEvery)  # fmt: skip
    lg.run(generations=1)
    every = {(call.config.side, call.config.schedule.evalEvery) for call in lg.fakeTrainer.calls}
    assert every == {(ToySide.chaser, 1000), (ToySide.runner, PPOSchedule().evalEvery)}  # each side its own
    assert all(call.config.schedule.patience == PPOSchedule().patience for call in lg.fakeTrainer.calls)
    assert all(call.config.ppo == PPOConfig() for call in lg.fakeTrainer.calls)
    # each side's runs take its own PPO settings: a long game wants larger batches than a short one
    chasers = PPOConfig(learningRate=1e-4, gaeLambda=0.99, collectSteps=4096, buffer=4096)
    perSide = newLeague(tmp_path / "per-side", **budgets(3000, 3000), ppo={"chaser": chasers})
    perSide.run(generations=1)
    settings = {(call.config.side, call.config.ppo) for call in perSide.fakeTrainer.calls}
    assert settings == {(ToySide.chaser, chasers), (ToySide.runner, PPOConfig())}


def test_each_sides_runs_take_its_auxiliary_step_settings(tmp_path):
    chasers = AuxiliaryConfig(passes=1, learningRate=1e-4)
    lg = newLeague(tmp_path, **budgets(3000, 3000), auxiliary={"chaser": chasers})
    lg.run(generations=1)
    settings = {(call.config.side, call.config.auxiliary) for call in lg.fakeTrainer.calls}
    assert settings == {(ToySide.chaser, chasers), (ToySide.runner, AuxiliaryConfig())}


def test_a_base_network_takes_auxiliary_heads_when_its_side_turns_them_on(tmp_path):
    # a league goes on from a trained network without heads: its copy has them, to start fresh
    lg = newLeague(tmp_path, heads={"chaser": True})
    chaser = Checkpoint.load(checkpointPath(lg.population.base(ToySide.chaser)))
    runner = Checkpoint.load(checkpointPath(lg.population.base(ToySide.runner)))
    saved = Checkpoint.load(tmp_path / "base" / "chaser.pt")
    assert chaser.network == saved.network.withAuxiliary(auxiliary=True) and chaser.actor.keys() == saved.actor.keys()
    assert runner.network == Checkpoint.load(tmp_path / "base" / "runner.pt").network  # as it is


# ---------- the main exploiter ----------


def test_a_main_exploiter_trains_against_the_other_sides_new_main(tmp_path, caplog):
    lg = newLeague(tmp_path, score=evenScore)  # even with the main from the start: no curriculum
    lg.run(generations=3)
    r = lg.registry
    exploiterCalls = callsOf(lg.fakeTrainer, Role.exploiter)
    assert [(c.generation, c.side) for c in exploiterCalls] == [(g, side) for g in (1, 2, 3) for side in ToySide]
    for call in exploiterCalls:
        target = r.population.player(
            present(present(r.generations.response(call.generation, call.side.opponent, Role.main)).championId)
        )
        assert target.generation == call.generation  # the main that trained in this generation
        assert mixOf(call) == pytest.approx({target.spec: 1.0})
        verdict = present(
            r.generations.verdict(present(r.generations.response(call.generation, call.side, Role.exploiter)).id)
        )
        assert verdict.curriculum is False and verdict.joins is not None
        assert any(
            f"{call.side.value} main exploiter" in line and f"against {target.name} 100%" in line
            for line in caplog.messages
        )


def test_a_main_exploiter_probes_and_checks_against_the_main_relative_to_its_sides_mix(tmp_path, caplog):
    lg = newLeague(tmp_path, score=exploitersBeatTheMains)
    lg.run(generations=1)
    r = lg.registry
    for side in ToySide:
        verdict = present(r.generations.verdict(present(r.generations.response(1, side, Role.exploiter)).id))
        target = present(r.population.latestChampion(side.opponent))
        start = r.generations.startMix(1)
        own = {p.id: start[p.id] for p in r.population.players(side) if start.get(p.id, 0.0) > MIN_WEIGHT}
        table = MetaGame.of(r.population.players(ToySide.runner), r.population.players(ToySide.chaser), r.matches.all())
        assert verdict.mixRate == pytest.approx(
            sum(w * table.winRate(r.population.player(i), target) for i, w in own.items())
        )
        assert verdict.probeRate == pytest.approx(0.5)  # the base network: even against the main
        assert verdict.checkRate == pytest.approx(0.9)  # its run's end: beats the main
        assert verdict.exploited and verdict.joins and verdict.resets
        assert any(
            f"{side.value} main exploiter check: 90%" in line and "exploited it" in line for line in caplog.messages
        )


def test_a_main_exploiter_that_exploited_the_main_joins_and_resets_to_the_base_network(tmp_path):
    lg = newLeague(tmp_path, score=exploitersBeatTheMains)
    lg.run(generations=2)
    r = lg.registry
    for side in ToySide:
        runs = r.generations.responses(side, Role.exploiter)
        assert all(run.championId is not None for run in runs)  # both joined
        assert [(run.init, run.parentId) for run in runs] == [(baseOf(tmp_path, side), None)] * 2


def test_a_main_exploiter_continues_until_its_timeout_then_joins_and_resets(tmp_path, caplog):
    lg = newLeague(tmp_path, score=evenScore)  # never exploits a main
    lg.run(generations=5)
    r = lg.registry
    for side in ToySide:
        runs = r.generations.responses(side, Role.exploiter)
        base = baseOf(tmp_path, side)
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
    if runner.endswith("base/runner.pt") and isNetwork(chaser):
        return 0.0 if isMain(chaser) else 0.5
    if isNetwork(runner) and isNetwork(chaser):
        return 0.5
    if isNetwork(runner):
        return 0.6
    if isNetwork(chaser):
        return 0.3
    return penniesScore(runner, chaser)


def test_a_struggling_main_exploiter_plays_half_its_games_against_past_mains_it_can_beat(tmp_path, caplog):
    imported = saveCheckpoint(tmp_path / "seeds" / "old-chaser" / "best.pt", ToySide.chaser)
    lg = newLeague(tmp_path, score=baseRunnerStrugglesAgainstMains, imports=[str(imported)])
    lg.run(generations=1)
    r = lg.registry
    call = callsOf(lg.fakeTrainer, Role.exploiter)[0]
    assert call.side == ToySide.runner
    target, old = (
        present(r.population.latestChampion(ToySide.chaser)),
        next(p for p in r.population.players(ToySide.chaser) if p.role is None and p.kind == PlayerKind.network),
    )
    assert mixOf(call) == pytest.approx({target.spec: 0.5, old.spec: 0.5})  # an import counts as a past main
    verdict = present(r.generations.verdict(present(r.generations.response(1, ToySide.runner, Role.exploiter)).id))
    assert verdict.probeRate == 0.0 and verdict.curriculum
    assert any("runner main exploiter probe: 0%" in line and "with a curriculum" in line for line in caplog.messages)


def test_a_struggling_main_exploiter_with_no_past_mains_plays_only_the_main(tmp_path):
    lg = newLeague(tmp_path, score=baseRunnerStrugglesAgainstMains)
    lg.run(generations=1)
    call = callsOf(lg.fakeTrainer, Role.exploiter)[0]
    assert mixOf(call) == pytest.approx({present(lg.registry.population.latestChampion(ToySide.chaser)).spec: 1.0})


# ---------- the league exploiter ----------


def test_a_league_exploiters_snapshot_joins_every_run(tmp_path):
    lg = newLeague(tmp_path, score=byStrength(laterChampionsAreStronger))
    lg.run(generations=2)
    for generation in (1, 2):
        for side in ToySide:
            response = present(lg.registry.generations.response(generation, side, Role.leagueExploiter))
            assert response.championId is not None


@pytest.mark.parametrize("chance", [0.0, 1.0])
def test_a_league_exploiter_resets_by_its_chance(tmp_path, chance):
    lg = newLeague(tmp_path, leagueResetChance=chance)
    lg.run(generations=3)
    r = lg.registry
    for side in ToySide:
        runs = r.generations.responses(side, Role.leagueExploiter)
        if chance == 1.0:
            assert [(run.init, run.parentId) for run in runs] == [(baseOf(tmp_path, side), None)] * 3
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
    snapshots = {(GAME.side(p.side), present(p.role)): p for p in champions(r, 1)}
    assert len(champions(r, 1)) == 6 and set(snapshots) == {(side, role) for side in ToySide for role in Role}
    for (side, role), snapshot in snapshots.items():
        assert (snapshot.kind, snapshot.name) == (PlayerKind.network, f"league-join-g1{role.runSuffix}-{side.value}")
        # the end of the run, in the league's runs/
        assert snapshot.path == portable(tmp_path / "league" / "runs" / snapshot.name / "last.pt")
        assert present(r.generations.response(1, side, role)).championId == snapshot.id
        assert snapshot.games == 6 * len(r.population.players(side.opponent))
        assert f"generation 1: {side.value} {role.value} {snapshot.name} joins" in caplog.messages
    assert all(p.role is None for p in r.population.players() if p.kind == PlayerKind.bot)
    new = [(m.firstId, m.secondId) for m in (m for m in r.matches.all() if m.id > seen)]
    allPairs = {
        (j.id, p.id) for j in r.population.players(ToySide.runner) for p in r.population.players(ToySide.chaser)
    }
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
    for side in ToySide:
        for p in r.population.players(side):
            assert p.rating == pytest.approx(equilibrium.ratings[side][p.id])
            assert p.weight == pytest.approx(equilibrium.weights[side][p.id])
        assert sum(p.weight for p in r.population.players(side)) == pytest.approx(1.0)
    generations = r.generations.all()
    assert [g.id for g in generations] == [1, 2] and all(g.finished is not None for g in generations)
    assert generations[-1].value == pytest.approx(equilibrium.value)
    assert len(r.generations.responses()) == 12 and all(
        (b.lastRate, b.randomRate) == (0.75, 0.25) for b in r.generations.responses()
    )
    assert any("generation 2 done: runner's equilibrium win rate" in line for line in caplog.messages)


def test_the_mains_play_their_fixed_pool_on_more_games_and_the_exploiters_dont(tmp_path):
    lg = newLeague(tmp_path, score=networkVsBots, evalGames=10, poolGames=40)
    lg.run(generations=2)
    r = lg.registry
    played = _gamesPlayed(r)
    for side in ToySide:
        for player in networks(r, side):
            games = [played[pair] for pair in _poolPairs(r, side, player.id)]
            assert games == [40 if player.role == Role.main else 10] * len(games)
    extra = [m for m in r.matches.all() if m.games == 30]
    assert extra and all(m.seed == match_seeds.matchSeed(m.firstId, m.secondId) + 10 for m in extra)
    # strength: the mains' 95% bands are about half as wide as the exploiters'
    points = strengthPoints(GAME, r, ToySide.runner)
    main = next(p for p in points if p.role == Role.main)
    exploiter = next(p for p in points if p.role != Role.main)
    assert main.interval[1] - main.interval[0] < 0.6 * (exploiter.interval[1] - exploiter.interval[0])


def _poolPairs(r: Registry, side: ToySide, playerId: int) -> list[tuple[int, int]]:
    """The player's pairs with its fixed pool, the runner first."""
    if side == ToySide.runner:
        return [(playerId, opponent.id) for opponent in pool(GAME, r, side)]
    return [(opponent.id, playerId) for opponent in pool(GAME, r, side)]


def _gamesPlayed(r: Registry) -> dict[tuple[int, int], int]:
    """The games each pair played, over all its matches."""
    played: dict[tuple[int, int], int] = {}
    for m in r.matches.all():
        played[(m.firstId, m.secondId)] = played.get((m.firstId, m.secondId), 0) + m.games
    return played


@pytest.mark.parametrize("telemetry", [True, False])
def test_a_leagues_telemetry_switch_is_its_runs_too(tmp_path, telemetry):
    lg = newLeague(tmp_path, telemetry=telemetry)
    lg.run(generations=1)
    assert lg.fakeTrainer.calls and all(call.config.telemetry == telemetry for call in lg.fakeTrainer.calls)
