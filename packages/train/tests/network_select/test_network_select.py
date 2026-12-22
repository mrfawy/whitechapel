"""A network selection (train/network_select/) on the toy chase, an asymmetric
game (its runners and chasers are two populations): warm-ups, then rounds of
training on the meta-game's mixes and a payoff matrix played on fixed games."""

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from packages.train.tests.network_select.selection_fakes import (
    FakeImitator,
    FakeTrainer,
    candidateId,
    makePolicy,
    trainedIn,
    trainedRounds,
)
from whitechapel.core.population import populationsOf
from whitechapel.toy.toy import CHASERS, GAME, GAME_OPTION, RUNNERS
from whitechapel.train import paths
from whitechapel.train.estimate import NOISE_Z
from whitechapel.train.network_select import network_select
from whitechapel.train.network_select.__main__ import configOf, parseArgs
from whitechapel.train.network_select.candidate_grid import candidateGrid
from whitechapel.train.network_select.network_select import NetworkSelect
from whitechapel.train.network_select.network_select_config import NetworkSelectConfig
from whitechapel.train.network_select.report_cells import meanOf
from whitechapel.train.network_select.round_record import RoundRecord
from whitechapel.train.network_select.selection_workers import SelectionWorkers
from whitechapel.train.network_select.training_record import TrainingRecord
from whitechapel.train.population_roles import PopulationRoles
from whitechapel.train.ppo_config import PPOConfig
from whitechapel.train.tally import Tally

POPULATIONS = populationsOf(GAME)  # player.runner, player.chaser


class FakeMatches:
    """Runner 2 wins 70%, the other runners 40%; a trained candidate gains 5 points a
    round it trained. After `stopAfter` matches, the machine goes down."""

    def __init__(self, gain=0.05, stopAfter: int | None = None):
        self.jobs, self.gain, self.stopAfter, self.played = [], gain, stopAfter, 0

    def __call__(self, game, jobs, workers):
        self.jobs.append(list(jobs))
        for job in jobs:
            if self.stopAfter is not None and self.played >= self.stopAfter:
                raise RuntimeError("the machine went down")
            self.played += 1
            rate = (0.7 if candidateId(job.firstSpec) == "player.runner-2" else 0.4) + self.gain * (
                trainedRounds(job.firstSpec) - trainedRounds(job.secondSpec)
            )
            wins = round(rate * job.games)
            yield job, Tally(job.games, {"runner": wins, "chaser": job.games - wins})


def grid(players, critic=None, **actor):
    """The population's grid of these actor values (net, layers, hidden,
    headWidth, headLayers); the critic's given by field (the actor's when left out)."""
    return candidateGrid(players, actor, {field: (critic or {}).get(field, [None]) for field in actor})


def candidates(runner=(1, 2, 3), chaser=(1, 2)):
    small = {"net": ["gnn"], "hidden": [8], "headWidth": [0], "headLayers": [None]}
    return grid(RUNNERS, layers=list(runner), **small) + grid(CHASERS, layers=list(chaser), **small)


def config(**overrides) -> NetworkSelectConfig:
    settings = {
        "name": "e",
        "populations": POPULATIONS,
        "candidates": candidates(),
        "games": 20,
        "maxRounds": 2,
        "parallel": 1,
        # each population's candidates copy its greedy bot, from its games against its opponents' pool
        "roles": {p.name: PopulationRoles(teacher="greedy", pool=("greedy", "random")) for p in POPULATIONS},
    }
    return NetworkSelectConfig(**{**settings, **overrides})


def selection(tmp_path, trainer=None, matches=None, **overrides):
    fakes = SimpleNamespace(imitator=FakeImitator(), trainer=trainer or FakeTrainer(), matches=matches or FakeMatches())
    workers = SelectionWorkers(fakes.imitator, fakes.trainer, fakes.matches, makePolicy)
    run = NetworkSelect(config(**overrides), GAME, workers, root=tmp_path)
    return run, fakes


def roundOf(run, number) -> RoundRecord:
    return RoundRecord.load(run.roundPath(number), POPULATIONS)


def test_the_candidates_are_every_combination_numbered_in_order():
    made = grid(CHASERS, net=["gnn"], layers=[2, 3], hidden=[64, 128], headWidth=[64], headLayers=[2, 3])
    assert [c.id for c in made] == [f"player.chaser-{i}" for i in range(1, 9)]
    assert {c.population for c in made} == {"player.chaser"}
    assert [c.network.name for c in made[:3]] == ["gnn2x64h64", "gnn2x64h64x3", "gnn2x128h64"]
    with pytest.raises(ValueError, match="need a head width"):
        grid(RUNNERS, net=["gnn"], layers=[2], hidden=[64], headWidth=[0, 64], headLayers=[2, 3])
    with pytest.raises(ValueError, match="more than once"):
        grid(RUNNERS, net=["gnn"], layers=[2, 2], hidden=[64], headWidth=[0], headLayers=[None])


def test_a_critic_left_out_has_each_candidates_actor_shape_and_its_own_values_multiply_the_grid():
    same = grid(CHASERS, net=["gnn"], layers=[2], hidden=[64, 128], headWidth=[64], headLayers=[None])
    assert [c.network.name for c in same] == ["gnn2x64h64", "gnn2x128h64"]
    assert all(c.network.critic is None for c in same)
    own = grid(
        CHASERS,
        net=["gnn"],
        layers=[2],
        hidden=[64, 128],
        headWidth=[64],
        headLayers=[None],
        critic={"hidden": [32, 64], "headWidth": [0]},
    )
    assert [c.network.name for c in own] == [
        "gnn2x64h64+gnn2x32",
        "gnn2x64h64+gnn2x64",
        "gnn2x128h64+gnn2x32",
        "gnn2x128h64+gnn2x64",
    ]


def test_every_candidate_copies_its_populations_teacher_from_the_master_seed(tmp_path):
    run, fakes = selection(tmp_path, seed=7)
    run.run()
    assert [(c.population, c.network.shape.layers) for c in fakes.imitator.calls] == [
        (RUNNERS, 1),
        (RUNNERS, 2),
        (RUNNERS, 3),
        (CHASERS, 1),
        (CHASERS, 2),
    ]
    assert {c.seed for c in fakes.imitator.calls} == {7}
    teachers = [c.stage.teacher for c in fakes.imitator.calls]
    assert teachers == ["greedy"] * 5  # each population's teacher


def test_round_0_plays_every_pairing_on_the_same_games_and_finds_the_nash_mixes(tmp_path):
    run, fakes = selection(tmp_path, maxRounds=0)
    assert run.run().startswith("stopped after 0 rounds")
    [jobs] = fakes.matches.jobs
    assert len(jobs) == 6 and {(j.games, j.seed) for j in jobs} == {(20, run.config.matrixSeed)}
    assert {candidateId(j.firstSpec).split("-")[0] for j in jobs} == {"player.runner"}  # the runners' seat first
    first = roundOf(run, 0)
    assert first.matrix[1] == (0.7, 0.7) and first.matrix[0] == (0.4, 0.4)
    assert list(first.nash(RUNNERS)) == [0.0, 1.0, 0.0]  # runner 2 dominates
    assert set(first.mixes) == {"player.runner", "player.chaser"}
    rates, margins = first.strengths()["player.runner"]
    assert list(rates) == pytest.approx([0.4, 0.7, 0.4]) and margins[1] == pytest.approx(NOISE_Z * np.sqrt(0.21 / 20))


def test_every_candidate_trains_the_same_budget_on_from_its_checkpoint_against_its_opponents_mix(tmp_path):
    run, fakes = selection(tmp_path, maxRounds=2, budget=1_000)
    run.run()
    first = roundOf(run, 0)
    roundOne = [r for r in fakes.trainer.calls if "-r1-" in r.runPrefix]
    names = sorted(trainedIn(r, 1) for r in roundOne)
    assert names == [*(f"player.chaser-{i}" for i in (1, 2)), *(f"player.runner-{i}" for i in (1, 2, 3))]
    assert {r.config.decisions for r in fakes.trainer.calls} == {1_000} and all(r.config.fullBudget for r in roundOne)
    for request in roundOne:
        name = trainedIn(request, 1)
        assert request.config.init == first.checkpoints[name]
        opponents = CHASERS if name.startswith("player.runner") else RUNNERS
        assert request.config.population == (RUNNERS if opponents == CHASERS else CHASERS)
        assert request.opponents.weights == pytest.approx(list(first.opponentMix(opponents, 0.2)))
    later = [r for r in fakes.trainer.calls if "-r2-" in r.runPrefix]
    after = roundOf(run, 1)
    assert all(r.config.init == after.checkpoints[trainedIn(r, 2)] for r in later)
    assert len(fakes.matches.jobs[1]) == 6  # every pairing again: every candidate trained


def test_each_populations_candidates_train_with_its_own_ppo_settings(tmp_path):
    chasers = PPOConfig(gaeLambda=0.99, collectSteps=4096, buffer=4096)
    run, fakes = selection(tmp_path, maxRounds=1, budget=1_000, ppo={"player.chaser": chasers})
    run.run()
    settings = {(request.config.population, request.config.ppo) for request in fakes.trainer.calls}
    assert settings == {(CHASERS, chasers), (RUNNERS, PPOConfig())}


def test_a_candidate_clearly_behind_for_two_rounds_is_dropped_down_to_the_finalists(tmp_path):
    run, fakes = selection(tmp_path, maxRounds=3, games=200, finalists=2)
    run.run()
    zero, one = roundOf(run, 0), roundOf(run, 1)
    assert zero.behind(RUNNERS) == one.behind(RUNNERS) == {"player.runner-1", "player.runner-3"}
    assert zero.dropped == {} and one.dropped == {"player.runner-1": 1}  # the weaker by name of two equals; two stay
    assert zero.behind(CHASERS) == set()  # the chasers are even
    roundTwo = {trainedIn(r, 2) for r in fakes.trainer.calls if "-r2-" in r.runPrefix}
    assert "player.runner-1" not in roundTwo and {"player.runner-2", "player.runner-3"} <= roundTwo
    # its pairings aren't played
    assert all(candidateId(j.firstSpec) != "player.runner-1" for j in fakes.matches.jobs[2])
    two = roundOf(run, 2)
    assert two.nash(RUNNERS)[0] == 0.0 and two.inPlay(RUNNERS) == ("player.runner-2", "player.runner-3")
    assert list(two.opponentMix(RUNNERS, 0.2)) == pytest.approx([0.0, 0.9, 0.1])
    assert "dropped: player.runner-1 after r1" in run.writeReport()


def record(**overrides) -> RoundRecord:
    """A round between runners 1 and 2 and chasers 1 and 2."""
    settings = {
        "populations": POPULATIONS,
        "round": 1,
        "games": 20,
        "candidates": {"player.runner": ("player.runner-1", "player.runner-2"), "player.chaser": ("player.chaser-1",)},
        "checkpoints": {"player.runner-1": "r.pt"},
        "matrix": ((0.4,), (0.7,)),
        "mixes": {"player.runner": (0.0, 1.0), "player.chaser": (1.0,)},
        "value": 0.7,
        "dropped": {},
    }
    return RoundRecord(**{**settings, **overrides})


def test_the_opponent_mix_keeps_every_candidate_in_play():
    assert list(record().opponentMix(RUNNERS, 0.2)) == pytest.approx([0.1, 0.9])


def test_a_round_is_saved_by_population_and_loads_back(tmp_path):
    record().save(tmp_path / "r1.json")
    saved = json.loads((tmp_path / "r1.json").read_text())
    assert list(saved) == ["round", "games", "candidates", "checkpoints", "matrix", "mixes", "value", "dropped"]
    assert set(saved["candidates"]) == set(saved["mixes"]) == {"player.runner", "player.chaser"}
    assert RoundRecord.load(tmp_path / "r1.json", POPULATIONS) == record()


def test_it_resumes_at_the_step_it_was_on(tmp_path):
    broken, _ = selection(tmp_path, trainer=FakeTrainer(failAfter=1))
    with pytest.raises(RuntimeError):
        broken.run()
    assert len(list((tmp_path / "e" / "training").glob("*.json"))) == 1
    resumed, fakes = selection(tmp_path)
    resumed.run()
    assert fakes.imitator.calls == [] and len(fakes.matches.jobs) == 2  # round 0 isn't played again
    assert len(fakes.trainer.calls) == 4 + 5  # the rest of round 1, then round 2
    whole, _ = selection(tmp_path / "whole")
    whole.run()
    for number in (1, 2):
        assert roundOf(resumed, number).matrix == roundOf(whole, number).matrix
    again, fakes = selection(tmp_path)
    again.run()
    assert fakes.trainer.calls == [] and fakes.matches.jobs == []


def test_a_round_whose_matches_stopped_plays_only_the_rest(tmp_path):
    broken, _ = selection(tmp_path, matches=FakeMatches(stopAfter=2), maxRounds=0)
    with pytest.raises(RuntimeError):
        broken.run()
    assert len(json.loads(broken.gamesPath(0).read_text())) == 2
    resumed, fakes = selection(tmp_path, maxRounds=0)
    resumed.run()
    assert len(fakes.matches.jobs[0]) == 4 and roundOf(resumed, 0).matrix[1] == (0.7, 0.7)
    assert not resumed.gamesPath(0).exists()


def test_it_stops_once_the_nash_mixes_hold_still(tmp_path):
    run, _ = selection(tmp_path, matches=FakeMatches(gain=0.0), maxRounds=10, stableRounds=2, stableBelow=0.05)
    assert run.run().startswith("stable after 2 rounds")
    assert not run.roundPath(3).exists()


def test_a_resumed_selection_keeps_its_candidates(tmp_path):
    run, _ = selection(tmp_path, maxRounds=0)
    run.run()
    other, _ = selection(tmp_path, maxRounds=0, candidates=candidates(runner=(1, 2)))
    with pytest.raises(ValueError, match="new name"):
        other.run()


def test_the_report_names_the_candidates_level_with_the_best_and_the_cheapest_of_them(tmp_path):
    run, _ = selection(tmp_path, maxRounds=2, budget=1_000)
    run.run()
    report = run.writeReport()
    # runner 2 is clearly the best; the chasers can't be told apart
    assert (
        "player.runner: level with the best (player.runner-2) on the mean of 2 rounds: player.runner-2; the cheapest"
        in report
    )
    assert "player.chaser: level with the best" in report
    assert "player.chaser-1, player.chaser-2; the cheapest of them: player.chaser-" in report
    # a mean of rounds is surer than any one of them
    assert meanOf([(0.4, 0.1), (0.6, 0.1)]) == pytest.approx((0.5, 0.1 / 2**0.5))


def test_the_report_ranks_each_populations_candidates_and_counts_their_training(tmp_path):
    run, _ = selection(tmp_path, maxRounds=2, budget=1_000)
    run.run()
    report = run.writeReport()
    runners = report.split("player.runner candidates")[1].split("player.chaser candidates")[0]
    rows = [line.split() for line in runners.splitlines() if line.startswith("player.runner-")]
    assert rows[0][0] == "player.runner-2" and rows[0][1] == "gnn2x8"  # the strongest first
    assert "network selection e: 2 rounds after the warm-up; stopped after 2 rounds" in report
    assert all("2,000" in row for row in rows)  # the same experience: two rounds of 1,000


def test_a_training_record_counts_its_speed(tmp_path):
    record = TrainingRecord("player.chaser-1", 1, 60_000, "run", "x.pt", 10.0)
    assert record.decisionsPerSecond == 100.0
    record.save(tmp_path / "t.json")
    assert TrainingRecord.load(tmp_path / "t.json") == record


def test_a_selection_checks_its_settings():
    with pytest.raises(ValueError, match="player.chaser candidates"):
        config(candidates=grid(RUNNERS, net=["gnn"], layers=[1], hidden=[8], headWidth=[0], headLayers=[None]))
    with pytest.raises(ValueError, match="epsilon"):
        config(epsilon=1.5)
    with pytest.raises(ValueError, match="at least 1"):
        config(finalists=0)


def test_a_selection_is_between_its_games_populations(tmp_path):
    with pytest.raises(ValueError, match="populations"):
        selection(tmp_path, populations=(RUNNERS, CHASERS)[::-1])


def test_a_config_file_is_a_selection(tmp_path):
    file = tmp_path / "network_select.toml"
    file.write_text(
        f'game = "{GAME_OPTION[1]}"\nname = "toy"\ngames = 100\nfinalists = 2\n'
        '[player.runner.actor]\nnet = "gnn"\nlayers = 2\nhidden = [64, 256]\nhead-width = [64, 128]\n'
        '[player.chaser.actor]\nnet = "gnn"\nlayers = 2\nhidden = 64\nhead-width = 64\n'
        "[player.chaser.critic]\nhidden = 32\n"
        '[player.runner]\nteacher = "greedy"\npool = ["greedy", "random"]\n'
        "[player.chaser.ppo]\ngae-lambda = 0.99\n"
    )
    loaded = configOf(GAME, parseArgs(GAME, [*GAME_OPTION, "--config", str(file)]))
    assert loaded.populations == POPULATIONS
    assert len(loaded.of(RUNNERS)) == 4 and len(loaded.of(CHASERS)) == 1
    assert [c.network.name for c in loaded.of(CHASERS)] == ["gnn2x64h64+gnn2x32h64"]
    assert (loaded.name, loaded.games, loaded.finalists) == ("toy", 100, 2)
    assert loaded.roles["player.runner"] == PopulationRoles(teacher="greedy", pool=("greedy", "random"))
    assert loaded.roles["player.chaser"] == PopulationRoles()
    assert loaded.ppoOf(CHASERS).gaeLambda == 0.99 and loaded.ppoOf(RUNNERS) == PPOConfig()


def test_the_selections_results_are_kept_apart_from_its_code():
    # results in the package's folder would be left out of every push, the code with them
    code = Path(network_select.__file__).parent
    assert paths.NETWORK_SELECTIONS.resolve() != code.resolve()
    assert not paths.NETWORK_SELECTIONS.resolve().is_relative_to(code.resolve())
