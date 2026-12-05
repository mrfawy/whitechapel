"""A network selection (training/network_select/): warm-ups, then rounds of
training on the meta-game's mixes and a payoff matrix played on fixed games."""

import json
import shutil
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("tianshou")  # needs the train group

from agents.checkpoint import Checkpoint
from agents.paths import SERVER
from rl.side import Side
from tests.rl.fixed_policy import FixedPolicy
from tests.rl.whitechapel import GAME, GAME_OPTION
from training import paths
from training.imitation.imitation_result import ImitationResult
from training.network_select import network_select
from training.network_select.__main__ import configOf, parseArgs
from training.network_select.candidate_grid import candidateGrid
from training.network_select.network_select import NetworkSelect
from training.network_select.network_select_config import NetworkSelectConfig
from training.network_select.round_record import RoundRecord
from training.network_select.training_record import TrainingRecord
from training.tally import Tally
from training.train_result import TrainResult


class FakeImitator:
    """Saves a new network of the candidate's shape as its copy."""

    def __init__(self):
        self.calls = []

    def __call__(self, game, stage, side, network, seed, out):
        self.calls.append(SimpleNamespace(stage=stage, side=side, network=network, seed=seed))
        Checkpoint.new(game, side, network, {}).save(out)
        return ImitationResult(rate=0.8, teacherRate=0.85, agreement=0.55, passShare=0.8)


class FakeTrainer:
    """Copies the start checkpoint as the run's last one; `failAfter` runs, it fails."""

    def __init__(self, failAfter: int | None = None):
        self.calls, self.failAfter = [], failAfter

    def __call__(self, request):
        if self.failAfter is not None and len(self.calls) >= self.failAfter:
            raise RuntimeError("the machine went down")
        self.calls.append(request)
        folder = request.checkpoints / request.runPrefix
        folder.mkdir(parents=True)
        shutil.copyfile(request.config.init, folder / "last.pt")
        return TrainResult(request.runPrefix, folder / "last.pt", folder / "last.pt", 0.5, 0.2, 0.0, 0.5, (), 120.0)


def jackId(spec: str) -> str:
    return Path(spec).stem.split("-r")[0]  # warm-up/jack-1.pt, checkpoints/jack-1-r2.pt


class FakeMatches:
    """Jack 2 wins 70%, the other Jacks 40%; a trained candidate gains 5 points a
    round it trained. After `stopAfter` matches, the machine goes down."""

    def __init__(self, gain=0.05, stopAfter: int | None = None):
        self.jobs, self.gain, self.stopAfter, self.played = [], gain, stopAfter, 0

    def __call__(self, game, jobs, workers):
        self.jobs.append(list(jobs))
        for job in jobs:
            if self.stopAfter is not None and self.played >= self.stopAfter:
                raise RuntimeError("the machine went down")
            self.played += 1
            rate = (0.7 if jackId(job.firstSpec) == "jack-2" else 0.4) + self.gain * (
                trainedRounds(job.firstSpec) - trainedRounds(job.secondSpec)
            )
            wins = round(rate * job.games)
            yield job, Tally(job.games, {"jack": wins, "police": job.games - wins})


def trainedRounds(spec: str) -> int:
    stem = Path(spec).stem
    return int(stem.split("-r")[1]) if "-r" in stem else 0


def candidates(jack=(1, 2, 3), police=(1, 2)):
    return candidateGrid(Side.jack, ["gnn"], list(jack), [8], [0], [None]) + candidateGrid(
        Side.police, ["gnn"], list(police), [8], [0], [None]
    )


def config(**overrides) -> NetworkSelectConfig:
    settings = {
        "name": "e",
        "sides": GAME.sides,
        "candidates": candidates(),
        "games": 20,
        "maxRounds": 2,
        "parallel": 1,
    }
    return NetworkSelectConfig(**{**settings, **overrides})


def makePolicy(side, spec):
    return FixedPolicy(side, 0)


def selection(tmp_path, trainer=None, matches=None, **overrides):
    fakes = SimpleNamespace(imitator=FakeImitator(), trainer=trainer or FakeTrainer(), matches=matches or FakeMatches())
    run = NetworkSelect(
        config(**overrides), GAME, fakes.imitator, fakes.trainer, fakes.matches, makePolicy, root=tmp_path
    )
    return run, fakes


def test_the_candidates_are_every_combination_numbered_in_order():
    grid = candidateGrid(Side.police, ["gnn"], [2, 3], [64, 128], [64], [2, 3])
    assert [c.id for c in grid] == [f"police-{i}" for i in range(1, 9)]
    assert [c.network.name for c in grid[:3]] == ["gnn2x64h64", "gnn2x64h64x3", "gnn2x128h64"]
    with pytest.raises(ValueError, match="need a head width"):
        candidateGrid(Side.jack, ["gnn"], [2], [64], [0, 64], [2, 3])
    with pytest.raises(ValueError, match="more than once"):
        candidateGrid(Side.jack, ["gnn"], [2, 2], [64], [0], [None])


def test_every_candidate_copies_its_sides_teacher_from_the_master_seed(tmp_path):
    run, fakes = selection(tmp_path, seed=7)
    run.run()
    assert [(c.side, c.network.layers) for c in fakes.imitator.calls] == [
        (Side.jack, 1),
        (Side.jack, 2),
        (Side.jack, 3),
        (Side.police, 1),
        (Side.police, 2),
    ]
    assert {c.seed for c in fakes.imitator.calls} == {7}
    teachers = [c.stage.teacher for c in fakes.imitator.calls]
    assert teachers == ["evasive"] * 3 + ["heuristic"] * 2  # no imports: the bots


def test_round_0_plays_every_pairing_on_the_same_games_and_finds_the_nash_mixes(tmp_path):
    run, fakes = selection(tmp_path, maxRounds=0)
    assert run.run().startswith("stopped after 0 rounds")
    [jobs] = fakes.matches.jobs
    assert len(jobs) == 6 and {(j.games, j.seed) for j in jobs} == {(20, run.config.matrixSeed)}
    first = RoundRecord.load(run.roundPath(0), GAME.sides)
    assert first.matrix[1] == (0.7, 0.7) and first.matrix[0] == (0.4, 0.4)
    assert list(first.nash(Side.jack)) == [0.0, 1.0, 0.0]  # Jack 2 dominates
    rates, margins = first.strengths()[Side.jack]
    assert list(rates) == pytest.approx([0.4, 0.7, 0.4]) and margins[1] == pytest.approx(1.96 * np.sqrt(0.21 / 20))


def test_every_candidate_trains_the_same_budget_on_from_its_checkpoint_against_the_other_sides_mix(tmp_path):
    run, fakes = selection(tmp_path, maxRounds=2, budget=1_000)
    run.run()
    first = RoundRecord.load(run.roundPath(0), GAME.sides)
    roundOne = [r for r in fakes.trainer.calls if "-r1-" in r.runPrefix]
    names = sorted(r.runPrefix.split("-r1-")[1] for r in roundOne)
    assert names == ["jack-1", "jack-2", "jack-3", "police-1", "police-2"]
    assert {r.config.decisions for r in fakes.trainer.calls} == {1_000} and all(r.config.fullBudget for r in roundOne)
    for request in roundOne:
        name = request.runPrefix.split("-r1-")[1]
        assert request.config.init == first.checkpoints[name]
        opponents = Side.police if name.startswith("jack") else Side.jack
        assert request.opponent.weights == pytest.approx(list(first.opponentMix(opponents, 0.2)))
    later = [r for r in fakes.trainer.calls if "-r2-" in r.runPrefix]
    after = RoundRecord.load(run.roundPath(1), GAME.sides)
    assert all(r.config.init == after.checkpoints[r.runPrefix.split("-r2-")[1]] for r in later)
    assert len(fakes.matches.jobs[1]) == 6  # every pairing again: every candidate trained


def test_a_candidate_clearly_behind_for_two_rounds_is_dropped_down_to_the_finalists(tmp_path):
    run, fakes = selection(tmp_path, maxRounds=3, games=200, finalists=2)
    run.run()
    zero, one = RoundRecord.load(run.roundPath(0), GAME.sides), RoundRecord.load(run.roundPath(1), GAME.sides)
    assert zero.behind(Side.jack) == one.behind(Side.jack) == {"jack-1", "jack-3"}
    assert zero.dropped == {} and one.dropped == {"jack-1": 1}  # the weaker by name of two equals; two stay
    assert zero.behind(Side.police) == set()  # the police are even
    roundTwo = {r.runPrefix.split("-r2-")[1] for r in fakes.trainer.calls if "-r2-" in r.runPrefix}
    assert "jack-1" not in roundTwo and {"jack-2", "jack-3"} <= roundTwo
    assert all(jackId(j.firstSpec) != "jack-1" for j in fakes.matches.jobs[2])  # its pairings aren't played
    two = RoundRecord.load(run.roundPath(2), GAME.sides)
    assert two.nash(Side.jack)[0] == 0.0 and two.inPlay(Side.jack) == ("jack-2", "jack-3")
    assert list(two.opponentMix(Side.jack, 0.2)) == pytest.approx([0.0, 0.9, 0.1])
    assert "dropped: jack-1 after r1" in run.writeReport()


def test_the_opponent_mix_keeps_every_candidate_in_play():
    record = RoundRecord(
        GAME.sides, 0, 20, ("jack-1", "jack-2"), ("police-1",), {}, ((0.4,), (0.7,)), (0.0, 1.0), (1.0,), 0.7, {}
    )
    assert list(record.opponentMix(Side.jack, 0.2)) == pytest.approx([0.1, 0.9])


def test_a_round_is_saved_with_the_keys_of_the_selections_in_progress(tmp_path):
    # a selection running on the training machine resumes from its saved rounds: their keys stay
    record = RoundRecord(
        GAME.sides,
        1,
        20,
        ("jack-1",),
        ("police-1", "police-2"),
        {"jack-1": "j.pt"},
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
    other, _ = selection(tmp_path, maxRounds=0, candidates=candidates(jack=(1, 2)))
    with pytest.raises(ValueError, match="new name"):
        other.run()


def test_the_report_ranks_each_sides_candidates_and_counts_their_training(tmp_path):
    run, _ = selection(tmp_path, maxRounds=2, budget=1_000)
    run.run()
    report = run.writeReport()
    jacks = report.split("jack candidates")[1].split("police candidates")[0]
    rows = [line.split() for line in jacks.splitlines() if line.startswith("jack-")]
    assert rows[0][0] == "jack-2" and rows[0][1] == "gnn2x8"  # the strongest first
    assert "network selection e: 2 rounds after the warm-up; stopped after 2 rounds" in report
    assert all("2,000" in row for row in rows)  # the same experience: two rounds of 1,000


def test_a_training_record_counts_its_speed(tmp_path):
    record = TrainingRecord("police-1", 1, 60_000, "run", "x.pt", 10.0)
    assert record.decisionsPerSecond == 100.0
    record.save(tmp_path / "t.json")
    assert TrainingRecord.load(tmp_path / "t.json") == record


def test_a_selection_checks_its_settings():
    with pytest.raises(ValueError, match="police candidates"):
        config(candidates=candidateGrid(Side.jack, ["gnn"], [1], [8], [0], [None]))
    with pytest.raises(ValueError, match="epsilon"):
        config(epsilon=1.5)
    with pytest.raises(ValueError, match="at least 1"):
        config(finalists=0)


def test_the_repos_network_select_config_is_a_selection():
    loaded = configOf(GAME, parseArgs(GAME, [*GAME_OPTION, "--config", str(SERVER / "config" / "network_select.toml")]))
    assert len(loaded.of(Side.jack)) == len(loaded.of(Side.police)) == 4
    assert "gnn2x64h64" in [c.network.name for c in loaded.of(Side.police)]
    settings = (loaded.games, loaded.epsilon, loaded.finalists, loaded.dropAfter, loaded.stableRounds)
    assert settings == (100, 0.2, 2, 2, 2)
    assert len(loaded.imports) == 2


def test_the_selections_results_are_kept_apart_from_its_code():
    # results in the package's folder would be left out of every push, the code with them
    code = Path(network_select.__file__).parent
    assert paths.NETWORK_SELECTIONS.resolve() != code.resolve()
    assert not paths.NETWORK_SELECTIONS.resolve().is_relative_to(code.resolve())
