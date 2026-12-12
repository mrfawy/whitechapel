"""A generation: the mains, the main exploiters, the league exploiters, their
runs, verdicts and snapshots (League.generation, doc/rl-review.md R6.3)."""

from typing import Any

import pytest
import torch

from packages.train.tests.league.fakes import FakeTrainer, specOf
from packages.train.tests.league.helpers import (
    GAME,
    baseOf,
    byStrength,
    callsOf,
    champions,
    evenScore,
    exploitersBeatTheMains,
    generationOf,
    isMain,
    isNetwork,
    laterChampionsAreStronger,
    mixOf,
    networkVsBots,
    newLeague,
    onlyShares,
    penniesScore,
    saveCheckpoint,
    solveNow,
    weightsNow,
)
from whitechapel.agents.paths import portable
from whitechapel.core.testing.present import present
from whitechapel.toy.toy_side import ToySide
from whitechapel.train.league import matches
from whitechapel.train.league.deployment import deploymentScores
from whitechapel.train.league.meta_game import MetaGame
from whitechapel.train.league.mixes import MIN_WEIGHT, mainMix, verificationWeights
from whitechapel.train.league.models import PlayerKind, Role
from whitechapel.train.league.progress import pool, strengthPoints
from whitechapel.train.league.progress_plots import writeReport
from whitechapel.train.ppo_config import PPOConfig

ROLES_IN_ORDER = [Role.main, Role.exploiter, Role.leagueExploiter]


def test_a_generation_trains_the_mains_then_the_main_exploiters_then_the_league_exploiters_runner_first(tmp_path):
    lg = newLeague(tmp_path, name="order")
    lg.run(generations=1)
    calls = lg.fakeTrainer.calls
    assert [(c.generation, c.side, c.role) for c in calls] == [
        (1, side, role) for role in ROLES_IN_ORDER for side in ToySide
    ]
    assert [c.mix.side for c in calls] == [ToySide.chaser, ToySide.runner] * 3
    assert [c.runPrefix for c in calls] == [
        f"league-order-g1{suffix}" for suffix in ("", "-exploiter", "-league-exploiter") for _ in ToySide
    ]


def test_without_exploiters_a_generation_trains_only_the_mains(tmp_path):
    lg = newLeague(tmp_path, mainExploiters=False, leagueExploiters=False)
    lg.run(generations=2)
    r = lg.registry
    assert [(c.generation, c.side, c.role) for c in lg.fakeTrainer.calls] == [
        (g, side, Role.main) for g in (1, 2) for side in ToySide
    ]
    assert {p.role for side in ToySide for p in r.players(side) if p.kind == PlayerKind.network} == {Role.main}
    assert all(r.latestChampion(side, role) is None for side in ToySide for role in ROLES_IN_ORDER[1:])


@pytest.mark.parametrize(
    ("option", "kept"), [("mainExploiters", Role.leagueExploiter), ("leagueExploiters", Role.exploiter)]
)
def test_either_kind_of_exploiter_can_be_left_out(tmp_path, option, kept):
    without: dict[str, Any] = {option: False}
    lg = newLeague(tmp_path, **without)
    lg.run(generations=1)
    assert {c.role for c in lg.fakeTrainer.calls} == {Role.main, kept}


def test_a_skipped_side_trains_nothing_and_keeps_its_players_while_the_other_side_trains(tmp_path, caplog):
    # a league that trained both sides, then resumed with the runner skipped; pruning would retire
    # every network outside the Nash mix after one generation
    prune: dict[str, Any] = {"maxNetworks": 0, "pruneAfter": 1}
    lg = newLeague(tmp_path, score=byStrength(laterChampionsAreStronger), **prune)
    lg.run(generations=1)
    runners = [(p.id, p.active) for p in lg.registry.players(ToySide.runner, activeOnly=False)]
    lg.registry.close()

    lg = newLeague(tmp_path, score=byStrength(laterChampionsAreStronger), skipSide="runner", **prune)
    lg.run(generations=2)
    r = lg.registry
    assert [(c.generation, c.side, c.role) for c in lg.fakeTrainer.calls] == [
        (g, ToySide.chaser, role) for g in (2, 3) for role in ROLES_IN_ORDER
    ]
    assert [(p.id, p.active) for p in r.players(ToySide.runner, activeOnly=False)] == runners  # as they were
    assert {p.generation for p in champions(r, 3)} == {3} and {p.side for p in champions(r, 3)} == {"chaser"}
    assert [g.finished is not None for g in r.generations()] == [True, True, True]  # matches and mixes go on
    assert "runner is skipped: its players stay as they are" in caplog.messages
    assert len(writeReport(GAME, r, tmp_path / "report")) > 1  # the report draws a side with no new players


def theFirstRunnerMainIsTheStrongest(spec: str) -> float:
    """A hidden strength: generation 1's runner main above the runner's later networks; chasers by generation."""
    generation = generationOf(spec)
    if generation is None:
        return 0.5 if isNetwork(spec) else 0.0
    if spec.endswith("-runner/last.pt"):
        return 3.0 if generation == 1 and isMain(spec) else 0.5
    return float(generation)


def test_a_skipped_sides_main_is_its_deployment_pick_not_its_newest(tmp_path, caplog):
    # the chaser's main plays it in self-play and the chaser's main exploiter targets it
    lg = newLeague(tmp_path, score=byStrength(theFirstRunnerMainIsTheStrongest))
    lg.run(generations=2)
    lg.registry.close()
    lg = newLeague(tmp_path, score=byStrength(theFirstRunnerMainIsTheStrongest), skipSide="runner")
    caplog.clear()
    lg.run(generations=1)
    r = lg.registry
    pick = deploymentScores(r, ToySide.runner)[0].player
    newest = present(r.latestChampion(ToySide.runner, Role.main))
    assert (pick.generation, newest.generation) == (1, 2)
    probes = [line for line in caplog.messages if "generation 3: chaser main exploiter probe" in line]
    assert len(probes) == 1 and f"against {pick.name}," in probes[0]
    (main,) = [c for c in lg.fakeTrainer.calls if c.role == Role.main]
    members = [specOf(m) for m in main.mix.members]
    assert pick.path in members
    assert main.mix.weights[members.index(pick.path)] >= lg.config.selfPlayShare  # its self-play share


def test_a_main_exploiter_needs_a_main_on_the_skipped_side(tmp_path):
    with pytest.raises(ValueError, match="the skipped runner has none"):
        newLeague(tmp_path, skipSide="runner").run(generations=1)
    lg = newLeague(tmp_path / "without", skipSide="runner", mainExploiters=False)
    lg.run(generations=1)
    assert [(c.side, c.role) for c in lg.fakeTrainer.calls] == [
        (ToySide.chaser, Role.main),
        (ToySide.chaser, Role.leagueExploiter),
    ]


# ---------- the main ----------


def test_with_only_the_nash_share_a_main_trains_against_the_other_sides_equilibrium_mix(tmp_path, caplog):
    lg = newLeague(tmp_path, **onlyShares(nash=1.0))
    lg.run(generations=1)
    runnerCall, chaserCall = callsOf(lg.fakeTrainer, Role.main)
    # the pennies equilibrium of the bots; the tracker, without weight, is left out
    assert [specOf(m) for m in runnerCall.mix.members] == ["greedy", "random"]
    assert runnerCall.mix.weights == pytest.approx([0.7, 0.3])
    assert [specOf(m) for m in chaserCall.mix.members] == ["greedy", "random"]
    assert chaserCall.mix.weights == pytest.approx([0.4, 0.6])
    assert any("against greedy 70%, random 30%" in line for line in caplog.messages)


def test_in_the_first_generation_a_main_has_only_the_nash_mix(tmp_path):
    """No main on the other side yet (self-play) and none of its own (verification): the Nash share is all."""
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
        startWeights = {side: weightsNow(lg.registry, side) for side in ToySide}
        lg.run(generations=1)
        for call in callsOf(lg.fakeTrainer, Role.main)[-2:]:
            expected = {spec: w for spec, w in startWeights[call.side.opponent].items() if w > MIN_WEIGHT}
            assert call.generation == generation
            assert mixOf(call) == pytest.approx(expected)


def test_later_a_mains_mix_adds_self_play_against_the_other_main_and_verification(tmp_path):
    """Generation 2: 35% the other side's generation-1 main, 50% the start mix,
    15% the past mains and main exploiters this main does worse against than its rating."""
    lg = newLeague(tmp_path, score=byStrength(laterChampionsAreStronger), exploitGap=0.0)  # exploiters join
    lg.run(generations=1)
    r = lg.registry
    start = {side: {p.id: p.weight for p in r.players(side)} for side in ToySide}
    table = MetaGame.of(r.players(ToySide.runner), r.players(ToySide.chaser), r.matches())
    expected = {}
    for side in ToySide:
        main, otherMain = present(r.latestChampion(side)), present(r.latestChampion(side.opponent))
        past = [o for o in r.players(side.opponent) if o.role == Role.exploiter]  # the other main is self-play
        rates = {o.id: table.winRate(main, o) for o in past}
        weights = mainMix(otherMain.id, start[side.opponent], verificationWeights(main.rating, rates), lg.config)
        expected[side] = {r.player(i).spec: w for i, w in weights.items() if w > MIN_WEIGHT}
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
        assert call.config.init == baseOf(tmp_path, call.side)
        response = present(r.response(1, call.side, call.role))
        assert (response.parentId, response.init) == (None, baseOf(tmp_path, call.side))
    assert all(
        p.path != baseOf(tmp_path, GAME.side(p.side)) for p in r.players(activeOnly=False)
    )  # the base isn't a player
    assert not (tmp_path / "league" / "plain-runner.pt").exists()


def test_a_league_without_base_networks_refuses_to_run(tmp_path):
    lg = newLeague(tmp_path, bases={"runner": None})
    with pytest.raises(ValueError, match="warm-up's networks"):
        lg.run(generations=1)


def test_later_generations_mains_continue_from_the_sides_latest_main(tmp_path):
    lg = newLeague(tmp_path)
    lg.run(generations=3)
    r = lg.registry
    for call in callsOf(lg.fakeTrainer, Role.main)[2:]:
        previous = r.player(present(present(r.response(call.generation - 1, call.side, Role.main)).championId))
        assert previous.role == Role.main
        assert call.config.init == previous.path
        response = present(r.response(call.generation, call.side, Role.main))
        assert (response.parentId, response.init) == (previous.id, previous.path)
        assert r.player(present(response.championId)).parentId == previous.id


def test_the_base_networks_shape_is_the_leagues(tmp_path):
    base = saveCheckpoint(tmp_path / "warmup" / "runner.pt", ToySide.runner, hidden=8, layers=1)
    lg = newLeague(tmp_path, bases={"runner": str(base)})
    lg.run(generations=1)
    for role in ROLES_IN_ORDER:
        run = present(lg.registry.response(1, ToySide.runner, role))
        assert torch.load(present(run.path))["layers"] == 1  # the fake run copies its start


def test_the_trainer_gets_the_league_training_args(tmp_path):
    lg = newLeague(tmp_path, name="args", mainBudget=4000, budget=3000, epoch=5000, envs=3, trainEval=4, seed=40)
    lg.run(generations=2)
    # seed + 6 * generation, + 2 per role (main, main exploiter, league exploiter), + 1 for the chaser
    calls = lg.fakeTrainer.calls
    assert len(calls) == 12
    against = {Role.main: "league-mix", Role.exploiter: "main", Role.leagueExploiter: "nash-mix"}
    for call in calls:
        c = call.config
        assert c.side == call.side and c.episode == GAME.episodes[-1]
        assert c.opponentLabel == against[call.role]
        assert c.fullBudget  # a run trains for the whole budget
        budget = 4000 if call.role == Role.main else 3000  # the main's own budget
        assert c.decisions == budget and c.epoch == min(5000, budget)
        assert c.envs == 3 and c.evalEpisodes == 4
        side = 0 if call.side == ToySide.runner else 1
        assert c.seed == 40 + 6 * call.generation + 2 * ROLES_IN_ORDER.index(call.role) + side
        assert c.init == present(lg.registry.response(call.generation, call.side, call.role)).init
        assert c.network is None  # a run's network is its start checkpoint's
        assert call.runPrefix == f"league-args-g{call.generation}{call.role.runSuffix}"


def test_a_league_run_evaluates_only_at_its_start_and_end_by_default(tmp_path):
    lg = newLeague(tmp_path, mainBudget=9000, budget=3000)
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
    first = [m for m in r.matches() if m.games == 10]
    extra = [m for m in r.matches() if m.games != 10]
    # the support of the mix solved on the first matches alone
    support = MetaGame.of(r.players(ToySide.runner), r.players(ToySide.chaser), first).solve().weights
    inMix = {side: {i for i, w in support[side].items() if w > MIN_WEIGHT} for side in ToySide}
    assert {(m.firstId, m.secondId) for m in extra} == {
        (j, p) for j in inMix[ToySide.runner] for p in inMix[ToySide.chaser]
    }
    assert all(m.games == 20 and m.seed == matches.matchSeed(m.firstId, m.secondId) + 10 for m in extra)

    lg.run(generations=1)  # pairs topped up once aren't again
    played: dict[tuple[int, int], int] = {}
    for m in lg.registry.matches():
        played[(m.firstId, m.secondId)] = played.get((m.firstId, m.secondId), 0) + m.games
    assert set(played.values()) <= {10, 30} and 30 in played.values()
    lg = newLeague(tmp_path / "small-epoch", budget=3000, epoch=1000)
    lg.run(generations=1)
    assert lg.fakeTrainer.calls[0].config.epoch == 1000
    assert lg.fakeTrainer.calls[0].config.ppo.learningRate == PPOConfig().learningRate
    slower = newLeague(tmp_path / "slower", budget=3000, learningRate=1e-4)
    slower.run(generations=1)
    assert {call.config.ppo.learningRate for call in slower.fakeTrainer.calls} == {1e-4}


# ---------- the main exploiter ----------


def test_a_main_exploiter_trains_against_the_other_sides_new_main(tmp_path, caplog):
    lg = newLeague(tmp_path, score=evenScore)  # even with the main from the start: no curriculum
    lg.run(generations=3)
    r = lg.registry
    exploiterCalls = callsOf(lg.fakeTrainer, Role.exploiter)
    assert [(c.generation, c.side) for c in exploiterCalls] == [(g, side) for g in (1, 2, 3) for side in ToySide]
    for call in exploiterCalls:
        target = r.player(present(present(r.response(call.generation, call.side.opponent, Role.main)).championId))
        assert target.generation == call.generation  # the main that trained in this generation
        assert call.mix.side == call.side.opponent
        assert mixOf(call) == pytest.approx({target.spec: 1.0})
        verdict = present(r.verdict(present(r.response(call.generation, call.side, Role.exploiter)).id))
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
        verdict = present(r.verdict(present(r.response(1, side, Role.exploiter)).id))
        target = present(r.latestChampion(side.opponent))
        start = r.startMix(1)
        own = {p.id: start[p.id] for p in r.players(side) if start.get(p.id, 0.0) > MIN_WEIGHT}
        table = MetaGame.of(r.players(ToySide.runner), r.players(ToySide.chaser), r.matches())
        assert verdict.mixRate == pytest.approx(sum(w * table.winRate(r.player(i), target) for i, w in own.items()))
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
        runs = r.responses(side, Role.exploiter)
        assert all(run.championId is not None for run in runs)  # both joined
        assert [(run.init, run.parentId) for run in runs] == [(baseOf(tmp_path, side), None)] * 2


def test_a_main_exploiter_continues_until_its_timeout_then_joins_and_resets(tmp_path, caplog):
    lg = newLeague(tmp_path, score=evenScore)  # never exploits a main
    lg.run(generations=5)
    r = lg.registry
    for side in ToySide:
        runs = r.responses(side, Role.exploiter)
        base = baseOf(tmp_path, side)
        assert [run.init for run in runs] == [base, runs[0].path, base, runs[2].path, base]
        assert all(run.parentId is None for run in runs)  # never continued from a snapshot that joined
        assert [run.championId is not None for run in runs] == [False, True, False, True, False]
        verdicts = [present(r.verdict(run.id)) for run in runs]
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
        present(r.latestChampion(ToySide.chaser)),
        next(p for p in r.players(ToySide.chaser) if p.role is None and p.kind == PlayerKind.network),
    )
    assert mixOf(call) == pytest.approx({target.spec: 0.5, old.spec: 0.5})  # an import counts as a past main
    verdict = present(r.verdict(present(r.response(1, ToySide.runner, Role.exploiter)).id))
    assert verdict.probeRate == 0.0 and verdict.curriculum
    assert any("runner main exploiter probe: 0%" in line and "with a curriculum" in line for line in caplog.messages)


def test_a_struggling_main_exploiter_with_no_past_mains_plays_only_the_main(tmp_path):
    lg = newLeague(tmp_path, score=baseRunnerStrugglesAgainstMains)
    lg.run(generations=1)
    call = callsOf(lg.fakeTrainer, Role.exploiter)[0]
    assert mixOf(call) == pytest.approx({present(lg.registry.latestChampion(ToySide.chaser)).spec: 1.0})


# ---------- the league exploiter ----------


def test_a_league_exploiter_trains_against_the_other_sides_start_mix_and_joins_every_run(tmp_path):
    lg = newLeague(tmp_path, score=byStrength(laterChampionsAreStronger))
    lg.bootstrap()
    for generation in (1, 2):
        start = {side: weightsNow(lg.registry, side) for side in ToySide}
        lg.run(generations=1)
        for call in callsOf(lg.fakeTrainer, Role.leagueExploiter)[-2:]:
            expected = {spec: w for spec, w in start[call.side.opponent].items() if w > MIN_WEIGHT}
            assert call.generation == generation and mixOf(call) == pytest.approx(expected)
            assert present(lg.registry.response(generation, call.side, Role.leagueExploiter)).championId is not None


@pytest.mark.parametrize("chance", [0.0, 1.0])
def test_a_league_exploiter_resets_by_its_chance(tmp_path, chance):
    lg = newLeague(tmp_path, leagueResetChance=chance)
    lg.run(generations=3)
    r = lg.registry
    for side in ToySide:
        runs = r.responses(side, Role.leagueExploiter)
        if chance == 1.0:
            assert [(run.init, run.parentId) for run in runs] == [(baseOf(tmp_path, side), None)] * 3
        else:  # it continues from its own snapshot
            assert [run.parentId for run in runs] == [None, runs[0].championId, runs[1].championId]
            assert [run.init for run in runs[1:]] == [runs[0].path, runs[1].path]
        assert [present(r.verdict(run.id)).resets for run in runs] == [chance == 1.0] * 3


def test_a_league_exploiters_reset_draws_are_seeded_and_recorded(tmp_path):
    draws = []
    for name in ("a", "b"):
        lg = newLeague(tmp_path / name, seed=7)
        lg.run(generations=6)
        draws.append(
            [present(lg.registry.verdict(run.id)).resets for run in lg.registry.responses(role=Role.leagueExploiter)]
        )
    assert draws[0] == draws[1] and True in draws[0] and False in draws[0]


# ---------- joining ----------


def test_the_snapshots_join_with_their_role_and_play_every_opponent(tmp_path, caplog):
    lg = newLeague(tmp_path, name="join", evalGames=6, score=exploitersBeatTheMains)
    lg.bootstrap()
    r = lg.registry
    before = {(m.firstId, m.secondId) for m in r.matches()}
    seen = r.matches()[-1].id
    lg.run(generations=1)
    snapshots = {(GAME.side(p.side), present(p.role)): p for p in champions(r, 1)}
    assert len(champions(r, 1)) == 6 and set(snapshots) == {(side, role) for side in ToySide for role in Role}
    for (side, role), snapshot in snapshots.items():
        assert (snapshot.kind, snapshot.name) == (PlayerKind.network, f"league-join-g1{role.runSuffix}-{side.value}")
        # the end of the run, in the league's runs/
        assert snapshot.path == portable(tmp_path / "league" / "runs" / snapshot.name / "last.pt")
        assert present(r.response(1, side, role)).championId == snapshot.id
        assert snapshot.games == 6 * len(r.players(side.opponent))
        assert f"generation 1: {side.value} {role.value} {snapshot.name} joins" in caplog.messages
    assert all(p.role is None for p in r.players() if p.kind == PlayerKind.bot)
    new = [(m.firstId, m.secondId) for m in (m for m in r.matches() if m.id > seen)]
    allPairs = {(j.id, p.id) for j in r.players(ToySide.runner) for p in r.players(ToySide.chaser)}
    assert sorted(new) == sorted(allPairs - before)  # every new pair once; probes and checks aren't table matches
    assert all(m.games == 6 for m in (m for m in r.matches() if m.id > seen))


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
        for p in r.players(side):
            assert p.rating == pytest.approx(equilibrium.ratings[side][p.id])
            assert p.weight == pytest.approx(equilibrium.weights[side][p.id])
        assert sum(p.weight for p in r.players(side)) == pytest.approx(1.0)
    generations = r.generations()
    assert [g.id for g in generations] == [1, 2] and all(g.finished is not None for g in generations)
    assert generations[-1].value == pytest.approx(equilibrium.value)
    assert len(r.responses()) == 12 and all((b.lastRate, b.randomRate) == (0.75, 0.25) for b in r.responses())
    assert any("generation 2 done: runner's equilibrium win rate" in line for line in caplog.messages)


def test_the_mains_play_their_fixed_pool_on_more_games_and_the_exploiters_dont(tmp_path):
    lg = newLeague(tmp_path, score=networkVsBots, evalGames=10, poolGames=40)
    lg.run(generations=2)
    r = lg.registry
    played: dict[tuple[int, int], int] = {}
    for m in r.matches():
        played[(m.firstId, m.secondId)] = played.get((m.firstId, m.secondId), 0) + m.games
    for side in ToySide:
        for player in (p for p in r.players(side) if p.kind == PlayerKind.network):
            for opponent in pool(r, side):
                pair = (player.id, opponent.id) if side == ToySide.runner else (opponent.id, player.id)
                assert played[pair] == (40 if player.role == Role.main else 10)
    extra = [m for m in r.matches() if m.games == 30]
    assert extra and all(m.seed == matches.matchSeed(m.firstId, m.secondId) + 10 for m in extra)
    # strength: the mains' 95% bands are about half as wide as the exploiters'
    points = {p.playerId: p for p in strengthPoints(GAME, r, ToySide.runner)}
    main = next(p for p in points.values() if p.role == Role.main)
    exploiter = next(p for p in points.values() if p.role != Role.main)
    assert main.interval[1] - main.interval[0] < 0.6 * (exploiter.interval[1] - exploiter.interval[0])
