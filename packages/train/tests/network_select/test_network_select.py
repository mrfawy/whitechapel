"""A network selection (train/network_select/): warm-ups, then rounds of
training on the meta-game's mixes and a payoff matrix played on fixed games."""

import json
import shutil
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from whitechapel.agents.checkpoint import Checkpoint
from whitechapel.toy.toy import GAME, GAME_OPTION
from whitechapel.toy.toy_rewards import ToyRewards
from whitechapel.toy.toy_side import ToySide
from whitechapel.train import paths
from whitechapel.train.estimate import NOISE_Z
from whitechapel.train.imitate_config import ImitateConfig
from whitechapel.train.network_select import network_select
from whitechapel.train.network_select.__main__ import configOf, parseArgs
from whitechapel.train.network_select.candidate_grid import candidateGrid
from whitechapel.train.network_select.network_select import NetworkSelect
from whitechapel.train.network_select.network_select_config import NetworkSelectConfig
from whitechapel.train.network_select.report_cells import meanOf
from whitechapel.train.network_select.round_record import RoundRecord
from whitechapel.train.network_select.selection_workers import SelectionWorkers
from whitechapel.train.network_select.training_record import TrainingRecord
from whitechapel.train.objective import Objective
from whitechapel.train.ppo_config import PPOConfig
from whitechapel.train.ppo_schedule import PPOSchedule
from whitechapel.train.side_roles import SideRoles
from whitechapel.train.tally import Tally
from whitechapel.train.train_result import TrainResult


class FakeImitator:
    """Stands in for the warm-up's trainer of imitate runs: saves a new network of
    the candidate's shape as the run's last checkpoint."""

    def __init__(self):
        self.calls = []

    def __call__(self, request):
        self.calls.append(request.config)
        last = request.checkpoints / request.config.runLabel / "last.pt"
        last.parent.mkdir(parents=True)
        Checkpoint.new(request.game, request.config.side, request.config.network, {}).save(last)
        return TrainResult(
            request.config.runLabel, last, last, 0.8, 0.1, 0.8, seconds=60.0, teacherRate=0.85, agreement=0.55
        )


class FakeTrainer:
    """Copies the start checkpoint as the run's last one; `failAfter` runs, it fails."""

    def __init__(self, failAfter: int | None = None):
        self.calls, self.failAfter = [], failAfter

    def __call__(self, request):
        if self.failAfter is not None and len(self.calls) >= self.failAfter:
            raise RuntimeError("the machine went down")
        self.calls.append(request)
        folder = request.checkpoints / request.config.runLabel
        folder.mkdir(parents=True)
        shutil.copyfile(request.config.start, folder / "last.pt")
        return TrainResult(request.config.runLabel, folder / "last.pt", folder / "last.pt", 0.5, 0.2, 0.5, (), 120.0)


def runnerId(spec: str) -> str:
    return Path(spec).stem.split("-r")[0]  # warm-up/runner-1.pt, checkpoints/runner-1-r2.pt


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
            rate = (0.7 if runnerId(job.firstSpec) == "runner-2" else 0.4) + self.gain * (
                trainedRounds(job.firstSpec) - trainedRounds(job.secondSpec)
            )
            wins = round(rate * job.games)
            yield job, Tally(job.games, {"runner": wins, "chaser": job.games - wins})


def trainedRounds(spec: str) -> int:
    stem = Path(spec).stem
    return int(stem.split("-r")[1]) if "-r" in stem else 0


def grid(side, critic=None, **actor):
    """The grid of these actor values (net, layers, hidden, headWidth,
    headLayers); the critic's given by field (the actor's when left out)."""
    return candidateGrid(side, actor, {field: (critic or {}).get(field, [None]) for field in actor})


def candidates(runner=(1, 2, 3), chaser=(1, 2)):
    small = {"net": ["gnn"], "hidden": [8], "headWidth": [0], "headLayers": [None]}
    return grid(ToySide.runner, layers=list(runner), **small) + grid(ToySide.chaser, layers=list(chaser), **small)


def config(**overrides) -> NetworkSelectConfig:
    settings = {
        "name": "e",
        "sides": GAME.sides,
        "candidates": candidates(),
        "games": 20,
        "maxRounds": 2,
        "parallel": 1,
        # each side's candidates copy its greedy bot, from its games against the other side's pool
        "roles": {side.value: SideRoles(pool=("greedy", "random")) for side in GAME.sides},
        "imitate": {side.value: ImitateConfig(teacher="greedy") for side in GAME.sides},
    }
    return NetworkSelectConfig(**{**settings, **overrides})


def selection(tmp_path, trainer=None, matches=None, **overrides):
    fakes = SimpleNamespace(imitator=FakeImitator(), trainer=trainer or FakeTrainer(), matches=matches or FakeMatches())
    workers = SelectionWorkers(fakes.imitator, fakes.trainer, fakes.matches)
    run = NetworkSelect(config(**overrides), GAME, workers, root=tmp_path)
    return run, fakes


def test_the_candidates_are_every_combination_numbered_in_order():
    made = grid(ToySide.chaser, net=["gnn"], layers=[2, 3], hidden=[64, 128], headWidth=[64], headLayers=[2, 3])
    assert [c.id for c in made] == [f"chaser-{i}" for i in range(1, 9)]
    assert [c.network.name for c in made[:3]] == ["gnn2x64h64", "gnn2x64h64x3", "gnn2x128h64"]
    with pytest.raises(ValueError, match="need a head width"):
        grid(ToySide.runner, net=["gnn"], layers=[2], hidden=[64], headWidth=[0, 64], headLayers=[2, 3])
    with pytest.raises(ValueError, match="more than once"):
        grid(ToySide.runner, net=["gnn"], layers=[2, 2], hidden=[64], headWidth=[0], headLayers=[None])


def test_a_critic_left_out_has_each_candidates_actor_shape_and_its_own_values_multiply_the_grid():
    same = grid(ToySide.chaser, net=["gnn"], layers=[2], hidden=[64, 128], headWidth=[64], headLayers=[None])
    assert [c.network.name for c in same] == ["gnn2x64h64", "gnn2x128h64"]
    assert all(c.network.critic is None for c in same)
    own = grid(
        ToySide.chaser,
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


def test_every_candidate_copies_its_sides_teacher_from_the_master_seed(tmp_path):
    run, fakes = selection(tmp_path, seed=7)
    run.run()
    assert [(c.side, c.network.shape.layers) for c in fakes.imitator.calls] == [
        (ToySide.runner, 1),
        (ToySide.runner, 2),
        (ToySide.runner, 3),
        (ToySide.chaser, 1),
        (ToySide.chaser, 2),
    ]
    assert {c.seed for c in fakes.imitator.calls} == {7}
    teachers = [c.imitate.teacher for c in fakes.imitator.calls]
    assert teachers == ["greedy"] * 5  # each side's teacher
    assert all(c.objective == Objective.imitate for c in fakes.imitator.calls)  # a warm-up is an imitate run
    assert [o.spec for o in fakes.imitator.calls[0].trainingOpponents] == ["greedy", "random"]  # the chaser's pool


def test_round_0_plays_every_pairing_on_the_same_games_and_finds_the_nash_mixes(tmp_path):
    run, fakes = selection(tmp_path, maxRounds=0)
    assert run.run().startswith("stopped after 0 rounds")
    [jobs] = fakes.matches.jobs
    assert len(jobs) == 6 and {(j.games, j.seed) for j in jobs} == {(20, run.config.matrixSeed)}
    first = RoundRecord.load(run.roundPath(0), GAME.sides)
    assert first.matrix[1] == (0.7, 0.7) and first.matrix[0] == (0.4, 0.4)
    assert list(first.nash(ToySide.runner)) == [0.0, 1.0, 0.0]  # runner 2 dominates
    rates, margins = first.strengths()[ToySide.runner]
    assert list(rates) == pytest.approx([0.4, 0.7, 0.4]) and margins[1] == pytest.approx(NOISE_Z * np.sqrt(0.21 / 20))


def test_every_candidate_trains_the_same_budget_on_from_its_checkpoint_against_the_other_sides_mix(tmp_path):
    run, fakes = selection(tmp_path, maxRounds=2, budget=1_000)
    run.run()
    first = RoundRecord.load(run.roundPath(0), GAME.sides)
    roundOne = [r for r in fakes.trainer.calls if "-r1-" in r.config.runLabel]
    names = sorted(r.config.runLabel.split("-r1-")[1] for r in roundOne)
    assert names == ["chaser-1", "chaser-2", "runner-1", "runner-2", "runner-3"]
    assert {r.config.schedule for r in fakes.trainer.calls} == {PPOSchedule(budget=1_000, evalEvery=1_000, patience=0)}
    for request in roundOne:
        name = request.config.runLabel.split("-r1-")[1]
        assert request.config.start == first.checkpoints[name]
        opponents = ToySide.chaser if name.startswith("runner") else ToySide.runner
        weights = [opponent.weight for opponent in request.config.trainingOpponents]
        assert weights == pytest.approx([w for w in first.opponentMix(opponents, 0.2) if w > 0])
    later = [r for r in fakes.trainer.calls if "-r2-" in r.config.runLabel]
    after = RoundRecord.load(run.roundPath(1), GAME.sides)
    assert all(r.config.start == after.checkpoints[r.config.runLabel.split("-r2-")[1]] for r in later)
    assert len(fakes.matches.jobs[1]) == 6  # every pairing again: every candidate trained


def test_each_sides_candidates_train_with_its_own_ppo_settings(tmp_path):
    chasers = PPOConfig(gaeLambda=0.99, collectSteps=4096, buffer=4096)
    run, fakes = selection(tmp_path, maxRounds=1, budget=1_000, ppo={"chaser": chasers})
    run.run()
    settings = {(request.config.side, request.config.ppo) for request in fakes.trainer.calls}
    assert settings == {(ToySide.chaser, chasers), (ToySide.runner, PPOConfig())}


def test_a_candidate_clearly_behind_for_two_rounds_is_dropped_down_to_the_finalists(tmp_path):
    run, fakes = selection(tmp_path, maxRounds=3, games=200, finalists=2)
    run.run()
    zero, one = RoundRecord.load(run.roundPath(0), GAME.sides), RoundRecord.load(run.roundPath(1), GAME.sides)
    assert zero.behind(ToySide.runner) == one.behind(ToySide.runner) == {"runner-1", "runner-3"}
    assert zero.dropped == {} and one.dropped == {"runner-1": 1}  # the weaker by name of two equals; two stay
    assert zero.behind(ToySide.chaser) == set()  # the chasers are even
    roundTwo = {r.config.runLabel.split("-r2-")[1] for r in fakes.trainer.calls if "-r2-" in r.config.runLabel}
    assert "runner-1" not in roundTwo and {"runner-2", "runner-3"} <= roundTwo
    assert all(runnerId(j.firstSpec) != "runner-1" for j in fakes.matches.jobs[2])  # its pairings aren't played
    two = RoundRecord.load(run.roundPath(2), GAME.sides)
    assert two.nash(ToySide.runner)[0] == 0.0 and two.inPlay(ToySide.runner) == ("runner-2", "runner-3")
    assert list(two.opponentMix(ToySide.runner, 0.2)) == pytest.approx([0.0, 0.9, 0.1])
    assert "dropped: runner-1 after r1" in run.writeReport()


def test_the_opponent_mix_keeps_every_candidate_in_play():
    record = RoundRecord(
        GAME.sides, 0, 20, ("runner-1", "runner-2"), ("chaser-1",), {}, ((0.4,), (0.7,)), (0.0, 1.0), (1.0,), 0.7, {}
    )
    assert list(record.opponentMix(ToySide.runner, 0.2)) == pytest.approx([0.1, 0.9])


def test_a_round_is_saved_with_the_keys_of_the_selections_in_progress(tmp_path):
    # a selection running on the training machine resumes from its saved rounds: their keys stay
    record = RoundRecord(
        GAME.sides,
        1,
        20,
        ("runner-1",),
        ("chaser-1", "chaser-2"),
        {"runner-1": "r.pt"},
        ((0.4, 0.6),),
        (1.0,),
        (0.5, 0.5),
        0.5,
        {},
    )
    record.save(tmp_path / "r1.json")
    saved = json.loads((tmp_path / "r1.json").read_text())
    assert list(saved) == ["round", "games", "jackIds", "policeIds", "checkpoints", "matrix", "jackNash"] + [
        "policeNash",
        "value",
        "dropped",
    ]
    assert RoundRecord.load(tmp_path / "r1.json", GAME.sides) == record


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
        resumedRound, wholeRound = (RoundRecord.load(e.roundPath(number), GAME.sides) for e in (resumed, whole))
        assert resumedRound.matrix == wholeRound.matrix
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
    assert len(fakes.matches.jobs[0]) == 4 and RoundRecord.load(resumed.roundPath(0), GAME.sides).matrix[1] == (
        0.7,
        0.7,
    )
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
    assert "runner: level with the best (runner-2) on the mean of 2 rounds: runner-2; the cheapest" in report
    assert "chaser: level with the best" in report and "chaser-1, chaser-2; the cheapest of them: chaser-" in report
    # a mean of rounds is surer than any one of them
    assert meanOf([(0.4, 0.1), (0.6, 0.1)]) == pytest.approx((0.5, 0.1 / 2**0.5))


def test_the_report_ranks_each_sides_candidates_and_counts_their_training(tmp_path):
    run, _ = selection(tmp_path, maxRounds=2, budget=1_000)
    run.run()
    report = run.writeReport()
    runners = report.split("runner candidates")[1].split("chaser candidates")[0]
    rows = [line.split() for line in runners.splitlines() if line.startswith("runner-")]
    assert rows[0][0] == "runner-2" and rows[0][1] == "gnn2x8"  # the strongest first
    assert "network selection e: 2 rounds after the warm-up; stopped after 2 rounds" in report
    assert all("2,000" in row for row in rows)  # the same experience: two rounds of 1,000


def test_a_training_record_counts_its_speed(tmp_path):
    record = TrainingRecord("chaser-1", 1, 60_000, "run", "x.pt", 10.0)
    assert record.decisionsPerSecond == 100.0
    record.save(tmp_path / "t.json")
    assert TrainingRecord.load(tmp_path / "t.json") == record


def test_a_selection_checks_its_settings():
    with pytest.raises(ValueError, match="chaser candidates"):
        config(candidates=grid(ToySide.runner, net=["gnn"], layers=[1], hidden=[8], headWidth=[0], headLayers=[None]))
    with pytest.raises(ValueError, match="epsilon"):
        config(epsilon=1.5)
    with pytest.raises(ValueError, match="at least 1"):
        config(finalists=0)


def test_a_config_file_is_a_selection(tmp_path):
    file = tmp_path / "network_select.toml"
    file.write_text(
        f'game = "{GAME_OPTION[1]}"\nname = "toy"\ngames = 100\nfinalists = 2\n'
        '[runner.actor]\nnet = "gnn"\nlayers = 2\nhidden = [64, 256]\nhead-width = [64, 128]\n'
        '[chaser.actor]\nnet = "gnn"\nlayers = 2\nhidden = 64\nhead-width = 64\n'
        "[chaser.critic]\nhidden = 32\n"
        '[runner]\npool = ["greedy", "random"]\n[runner.imitate]\nteacher = "greedy"\n[chaser.rewards]\ngamma = 0.9\n'
    )
    loaded = configOf(GAME, parseArgs(GAME, [*GAME_OPTION, "--config", str(file)]))
    assert len(loaded.of(ToySide.runner)) == 4 and len(loaded.of(ToySide.chaser)) == 1
    assert [c.network.name for c in loaded.of(ToySide.chaser)] == ["gnn2x64h64+gnn2x32h64"]
    assert (loaded.name, loaded.games, loaded.finalists) == ("toy", 100, 2)
    assert loaded.roles["runner"] == SideRoles(pool=("greedy", "random"))
    assert loaded.imitateOf(ToySide.runner) == ImitateConfig(teacher="greedy") and loaded.roles["chaser"] == SideRoles()
    assert loaded.rewardsOf(ToySide.chaser) == ToyRewards(gammaChaser=0.9)


def test_the_selections_results_are_kept_apart_from_its_code():
    # results in the package's folder would be left out of every push, the code with them
    code = Path(network_select.__file__).parent
    assert paths.NETWORK_SELECTIONS.resolve() != code.resolve()
    assert not paths.NETWORK_SELECTIONS.resolve().is_relative_to(code.resolve())
