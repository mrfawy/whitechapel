"""A generation: the mains, then the exploiters, their runs and snapshots (League.generation)."""

from typing import Any

import pytest

pytest.importorskip("tianshou")  # needs the train group

import torch

from rl.episode import Episode
from rl.networks import NetworkKind, NetworkSpec
from rl.paths import portable
from rl.side import Side
from tests.present import present
from tests.rl.league.fakes import FakeTrainer, specOf
from tests.rl.league.helpers import (
    byStrength,
    callsOf,
    champions,
    exploiterParents,
    laterChampionsAreStronger,
    mixOf,
    networks,
    newLeague,
    onlyShares,
    ratesByRole,
    saveCheckpoint,
    solveNow,
    weightsNow,
)
from training.league.mixes import MIN_WEIGHT
from training.league.models import PlayerKind, Role


def test_a_generation_trains_both_mains_then_both_exploiters_jack_first(tmp_path):
    lg = newLeague(tmp_path, name="order")
    lg.run(generations=1)
    calls = lg.fakeTrainer.calls
    assert [(c.generation, c.side, c.role) for c in calls] == [
        (1, Side.jack, Role.main),
        (1, Side.police, Role.main),
        (1, Side.jack, Role.exploiter),
        (1, Side.police, Role.exploiter),
    ]
    assert [c.mix.side for c in calls] == [Side.police, Side.jack, Side.police, Side.jack]
    assert [c.runPrefix for c in calls] == ["league-order-g1"] * 2 + ["league-order-g1-exploiter"] * 2


def test_without_exploiters_a_generation_trains_only_the_mains(tmp_path):
    lg = newLeague(tmp_path, exploiters=False)
    lg.run(generations=2)
    r = lg.registry
    assert [(c.generation, c.side, c.role) for c in lg.fakeTrainer.calls] == [
        (1, Side.jack, Role.main),
        (1, Side.police, Role.main),
        (2, Side.jack, Role.main),
        (2, Side.police, Role.main),
    ]
    assert r.responses(role=Role.exploiter) == []
    assert {p.role for side in Side for p in networks(r, side)} == {Role.main}
    assert all(r.latestChampion(side, Role.exploiter) is None for side in Side)


def test_with_only_the_nash_share_a_main_trains_against_the_other_sides_equilibrium_mix(tmp_path, caplog):
    lg = newLeague(tmp_path, **onlyShares(nash=1.0))
    lg.run(generations=1)
    jackCall, policeCall = callsOf(lg.fakeTrainer, Role.main)
    # the pennies equilibrium of the bots; the Jacks without weight are left out
    assert [specOf(m) for m in jackCall.mix.members] == ["heuristic", "random"]
    assert jackCall.mix.weights == pytest.approx([0.7, 0.3])
    assert [specOf(m) for m in policeCall.mix.members] == ["evasive", "wander"]
    assert policeCall.mix.weights == pytest.approx([0.4, 0.6])
    assert any("against heuristic 70%, random 30%" in line for line in caplog.messages)


def test_in_the_first_generation_a_mains_mix_is_its_nash_and_uniform_shares(tmp_path, caplog):
    """No main or exploiter has joined yet: their shares go to the others (Nash 0.4 and everyone 0.2, of 0.6)."""
    lg = newLeague(tmp_path)
    lg.run(generations=1)
    jackCall, policeCall = callsOf(lg.fakeTrainer, Role.main)
    assert mixOf(jackCall) == pytest.approx(
        {"heuristic": (0.4 * 0.7 + 0.2 / 2) / 0.6, "random": (0.4 * 0.3 + 0.2 / 2) / 0.6}
    )
    assert mixOf(policeCall) == pytest.approx(
        {
            "evasive": (0.4 * 0.4 + 0.2 / 4) / 0.6,
            "wander": (0.4 * 0.6 + 0.2 / 4) / 0.6,
            "random": (0.2 / 4) / 0.6,
            "shortest_path": (0.2 / 4) / 0.6,
        }
    )
    assert any("against heuristic 63%, random 37%" in line for line in caplog.messages)


def test_a_mains_nash_share_is_the_equilibrium_from_the_start_of_the_generation(tmp_path):
    """The police main trains against the same Jack mix as before Jack's main
    trained; in every generation the mix holds exactly the opponents with weight."""
    lg = newLeague(tmp_path, score=byStrength(laterChampionsAreStronger), **onlyShares(nash=1.0))
    lg.bootstrap()
    for generation in (1, 2, 3):
        startWeights = {side: weightsNow(lg.registry, side) for side in Side}
        lg.run(generations=1)
        for call in callsOf(lg.fakeTrainer, Role.main)[-2:]:
            expected = {spec: w for spec, w in startWeights[call.side.opponent].items() if w > MIN_WEIGHT}
            assert call.generation == generation
            assert mixOf(call) == pytest.approx(expected)


@pytest.mark.parametrize("exploiters", [True, False])
def test_a_mains_mix_puts_the_main_and_exploiter_shares_on_the_other_sides_previous_snapshots(tmp_path, exploiters):
    lg = newLeague(tmp_path, score=byStrength(laterChampionsAreStronger), exploiters=exploiters)
    lg.run(generations=1)
    r = lg.registry
    start = {side: weightsNow(r, side) for side in Side}
    previous = {
        side: (present(r.latestChampion(side, Role.main)), r.latestChampion(side, Role.exploiter)) for side in Side
    }
    lg.run(generations=1)
    for call in callsOf(lg.fakeTrainer, Role.main)[-2:]:
        nash, (main, exploiter) = start[call.side.opponent], previous[call.side.opponent]
        assert call.generation == 2 and main.generation == 1  # not the main that trained just before
        expected = {spec: 0.4 * w + 0.2 / len(nash) for spec, w in nash.items()}
        expected[main.spec] += 0.2
        if exploiters:
            expected[present(exploiter).spec] += 0.2
        total = 1.0 if exploiters else 0.8  # without an exploiter its share goes to the others
        assert mixOf(call) == pytest.approx({spec: w / total for spec, w in expected.items()})


def test_the_first_generation_starts_from_plain_networks_of_the_configured_shape(tmp_path):
    lg = newLeague(tmp_path, network=NetworkSpec(hidden=8, layers=1))
    lg.run(generations=1)
    r = lg.registry
    assert len(lg.fakeTrainer.calls) == 4
    for call in lg.fakeTrainer.calls:  # the mains and the exploiters
        plain = tmp_path / "league" / f"plain-{call.side.value}.pt"
        assert call.config.init == portable(plain)
        checkpoint = torch.load(plain)
        assert (checkpoint["side"], checkpoint["net"], checkpoint["hidden"], checkpoint["layers"]) == (
            call.side.value,
            "gnn",
            8,
            1,
        )
        response = present(r.response(1, call.side, call.role))
        assert (response.parentId, response.init) == (None, portable(plain))
        assert r.player(present(response.championId)).parentId is None
    assert all(p.kind == PlayerKind.bot for p in r.players(activeOnly=False) if p.generation is None)


def test_the_plain_networks_are_whatever_kind_the_spec_names(tmp_path):
    lg = newLeague(tmp_path, network=NetworkSpec(NetworkKind.gat, hidden=8, layers=1))
    lg.run(generations=1)
    for side in Side:
        checkpoint = torch.load(tmp_path / "league" / f"plain-{side.value}.pt")
        assert (checkpoint["net"], checkpoint["hidden"], checkpoint["layers"]) == ("gat", 8, 1)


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


@pytest.mark.parametrize("side", list(Side))
def test_a_start_checkpoint_is_where_that_sides_main_starts_in_the_first_generation_only(tmp_path, side):
    start = saveCheckpoint(tmp_path / "seeds" / f"start-{side.value}" / "best.pt", side, hidden=8, layers=2)
    option = "startJack" if side == Side.jack else "startPolice"
    starts: dict[str, Any] = {option: str(start)}
    lg = newLeague(tmp_path, network=NetworkSpec(hidden=8, layers=3), **starts)
    lg.run(generations=2)
    r = lg.registry
    plain = {s: portable(tmp_path / "league" / f"plain-{s.value}.pt") for s in Side}
    first = present(r.response(1, side, Role.main))
    assert (first.init, first.parentId) == (portable(start), None)
    firstMain = r.player(present(first.championId))
    assert torch.load(present(firstMain.path))["layers"] == 2  # the fake run copies its start
    second = present(r.response(2, side, Role.main))
    assert (second.init, second.parentId) == (firstMain.path, firstMain.id)  # then the main's own lineage
    assert present(r.response(1, side.opponent, Role.main)).init == plain[side.opponent]  # the other side: plain
    assert present(r.response(1, side, Role.exploiter)).init == plain[side]  # an exploiter starts from scratch
    assert all(p.path != portable(start) for p in r.players(activeOnly=False))  # the start isn't a player


def test_the_trainer_gets_the_league_training_args(tmp_path):
    lg = newLeague(tmp_path, name="args", budget=3000, epoch=5000, envs=3, trainEval=4, seed=40)
    lg.run(generations=2)
    # seed + 4 * generation, + 1 for the police, + 2 for an exploiter
    seeds = {
        (1, Side.jack, Role.main): 44,
        (1, Side.police, Role.main): 45,
        (1, Side.jack, Role.exploiter): 46,
        (1, Side.police, Role.exploiter): 47,
        (2, Side.jack, Role.main): 48,
        (2, Side.police, Role.main): 49,
        (2, Side.jack, Role.exploiter): 50,
        (2, Side.police, Role.exploiter): 51,
    }
    calls = lg.fakeTrainer.calls
    assert len(calls) == 8
    for call in calls:
        c = call.config
        assert c.side == call.side and c.episode == Episode.game
        assert c.opponentLabel == ("league-mix" if call.role == Role.main else "main")
        assert c.fullBudget  # a run trains for the whole budget
        assert c.decisions == 3000 and c.epoch == 3000  # min(epoch, budget)
        assert c.envs == 3 and c.evalEpisodes == 4
        assert c.seed == seeds[(call.generation, call.side, call.role)]
        assert c.init == present(lg.registry.response(call.generation, call.side, call.role)).init
        assert c.network is None  # a run's network is its start checkpoint's
        assert call.runPrefix == f"league-args-g{call.generation}" + (
            "-exploiter" if call.role == Role.exploiter else ""
        )
    lg = newLeague(tmp_path / "small-epoch", budget=3000, epoch=1000)
    lg.run(generations=1)
    assert lg.fakeTrainer.calls[0].config.epoch == 1000


def test_an_exploiter_trains_only_against_the_other_sides_new_main(tmp_path, caplog):
    lg = newLeague(tmp_path, score=byStrength(laterChampionsAreStronger))
    lg.run(generations=3)
    r = lg.registry
    exploiterCalls = callsOf(lg.fakeTrainer, Role.exploiter)
    assert [(c.generation, c.side) for c in exploiterCalls] == [(g, side) for g in (1, 2, 3) for side in Side]
    for call in exploiterCalls:
        target = r.player(present(present(r.response(call.generation, call.side.opponent, Role.main)).championId))
        assert target.generation == call.generation  # the main that trained in this generation
        assert call.mix.side == call.side.opponent
        assert mixOf(call) == pytest.approx({target.spec: 1.0})
        assert any(
            f"{call.side.value} exploiter" in line and f"against {target.name} 100%" in line for line in caplog.messages
        )


def test_an_exploiter_starts_from_scratch_after_exploiter_span_runs(tmp_path):
    lg = newLeague(tmp_path, exploiterSpan=2)  # rate 0.5: never reaches the target
    lg.run(generations=5)
    r = lg.registry
    for side in Side:
        assert exploiterParents(r, side) == [None, 1, None, 3, None]
        plain = portable(tmp_path / "league" / f"plain-{side.value}.pt")
        for run in r.responses(side, Role.exploiter):
            parent = r.player(run.parentId) if run.parentId else None
            assert run.init == (parent.path if parent else plain)
            assert parent is None or parent.role == Role.exploiter
        assert [b.generationId for b in r.exploiterRuns(side)] == [5]
        assert [b.parentId for b in r.responses(side, Role.main)][1:] == [
            b.championId for b in r.responses(side, Role.main)
        ][:-1]  # the mains never restart


def test_an_exploiter_starts_from_scratch_once_its_last_run_reached_the_target(tmp_path):
    rates = {1: 0.7, 2: 0.69, 3: 0.9, 4: 0.1}  # the target is 0.7: reached in generations 1 and 3
    trainer = FakeTrainer(tmp_path / "runs", rate=ratesByRole(0.95, lambda g: rates[g]))
    lg = newLeague(tmp_path, trainer=trainer)
    lg.run(generations=4)
    r = lg.registry
    for side in Side:
        assert exploiterParents(r, side) == [None, None, 2, None]
        assert [b.lastRate for b in r.responses(side, Role.exploiter)] == [0.7, 0.69, 0.9, 0.1]
        assert [b.parentId is None for b in r.responses(side, Role.main)] == [True, False, False, False]


def test_both_mains_and_both_exploiters_join_with_their_role_and_play_every_opponent(tmp_path, caplog):
    lg = newLeague(tmp_path, name="join", evalGames=6)
    lg.bootstrap()
    r = lg.registry
    before = {(m.jackId, m.policeId) for m in r.matches()}
    seen = r.matches()[-1].id
    lg.run(generations=1)
    snapshots = {(p.side, present(p.role)): p for p in champions(r, 1)}
    assert len(champions(r, 1)) == 4 and set(snapshots) == {(side, role) for side in Side for role in Role}
    for (side, role), snapshot in snapshots.items():
        suffix = "-exploiter" if role == Role.exploiter else ""
        assert (snapshot.kind, snapshot.name) == (PlayerKind.network, f"league-join-g1{suffix}-{side.value}")
        assert snapshot.path == portable(tmp_path / "runs" / snapshot.name / "last.pt")  # the end of the run
        assert present(r.response(1, side, role)).championId == snapshot.id
        assert snapshot.games == 6 * len(r.players(side.opponent))
        assert f"generation 1: {side.value} {role.value} {snapshot.name} joins" in caplog.messages
    assert all(p.role is None for p in r.players() if p.kind == PlayerKind.bot)
    new = [(m.jackId, m.policeId) for m in (m for m in r.matches() if m.id > seen)]
    allPairs = {(j.id, p.id) for j in r.players(Side.jack) for p in r.players(Side.police)}
    assert sorted(new) == sorted(allPairs - before)  # every new pair once, the snapshots' own matches too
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
    for side in Side:
        for p in r.players(side):
            assert p.rating == pytest.approx(equilibrium.ratings[side][p.id])
            assert p.weight == pytest.approx(equilibrium.weights[side][p.id])
        assert sum(p.weight for p in r.players(side)) == pytest.approx(1.0)
    generations = r.generations()
    assert [g.id for g in generations] == [1, 2] and all(g.finished is not None for g in generations)
    assert generations[-1].value == pytest.approx(equilibrium.value)
    assert len(r.responses()) == 8 and all((b.lastRate, b.randomRate) == (0.75, 0.25) for b in r.responses())
    assert any("generation 2 done: Jack's equilibrium win rate" in line for line in caplog.messages)
