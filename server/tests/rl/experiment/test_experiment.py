"""An experiment (training/experiment/): copies first, runs seed by seed, measured on fixed games."""

from pathlib import Path
from types import SimpleNamespace

import pytest

pytest.importorskip("tianshou")  # needs the train group

from rl.checkpoint import Checkpoint
from rl.networks import NetworkSpec
from rl.paths import SERVER
from rl.side import Side
from training.experiment.__main__ import configOf, parseArgs
from training.experiment.experiment import YARDSTICK_SEED, Experiment
from training.experiment.experiment_config import ExperimentConfig
from training.experiment.run_record import RunRecord
from training.imitation.imitation_result import ImitationResult
from training.league.match_result import MatchResult
from training.train_result import TrainResult

CURVE = ((0, 0.60), (20_000, 0.70), (40_000, 0.50))


class FakeImitator:
    """Saves a new network as the copy; `failing` networks copy badly."""

    def __init__(self, failing: tuple[str, ...] = ()):
        self.failing, self.calls = failing, []

    def __call__(self, stage, side, network, seed, out):
        self.calls.append(SimpleNamespace(stage=stage, side=side, network=network))
        Checkpoint.new(side, network, {}).save(out)
        rate = 0.2 if network.name in self.failing else 0.8
        return ImitationResult(rate=rate, teacherRate=0.85, agreement=0.55, passShare=0.8)


class FakeTrainer:
    def __init__(self):
        self.calls = []

    def __call__(self, request):
        self.calls.append(request)
        start = Path(request.config.init)
        return TrainResult(request.runPrefix, start, start, 0.7, 0.2, 0.0, 0.5, CURVE)


class FakeMatches:
    """Jack wins a quarter of every match."""

    def __init__(self):
        self.jobs = []

    def __call__(self, jobs, workers):
        self.jobs += jobs
        for job in jobs:
            yield job, MatchResult(job.games, job.games // 4, 0)


def config(**overrides) -> ExperimentConfig:
    settings = {
        "name": "e",
        "side": Side.police,
        "networks": (NetworkSpec.parse("gnn0x8"), NetworkSpec.parse("gnn1x8h8")),
        "opponent": "evasive",
        "yardsticks": ("evasive", "wander"),
        "seeds": (0, 1),
        "yardstickGames": 20,
    }
    return ExperimentConfig(**{**settings, **overrides})


def experiment(tmp_path, failing=(), **overrides):
    fakes = SimpleNamespace(imitator=FakeImitator(failing), trainer=FakeTrainer(), matches=FakeMatches())
    return Experiment(config(**overrides), fakes.imitator, fakes.trainer, fakes.matches, root=tmp_path), fakes


def test_every_network_is_copied_first_then_trained_seed_by_seed_from_its_copy(tmp_path):
    run, fakes = experiment(tmp_path)
    run.run()
    assert [c.network.name for c in fakes.imitator.calls] == ["gnn0x8", "gnn1x8h8"]
    assert [c.teacher for c in [fakes.imitator.calls[0].stage]] == ["heuristic"]  # no import: the bot teaches
    order = [(Path(r.config.init).stem, r.config.seed) for r in fakes.trainer.calls]
    assert order == [("gnn0x8", 0), ("gnn1x8h8", 0), ("gnn0x8", 1), ("gnn1x8h8", 1)]
    request = fakes.trainer.calls[0]
    assert request.config.fullBudget and request.config.decisions == 150_000
    assert request.config.opponentLabel == "evasive"
    assert request.checkpoints == tmp_path / "e" / "runs" and request.runPrefix == "e-gnn0x8-s0"
    record = RunRecord.load(run.recordPath(NetworkSpec.parse("gnn1x8h8"), 1))
    assert record.curve == CURVE and record.yardsticks == {"evasive": 0.75, "wander": 0.75}  # the police's rate
    assert record.start == 0.6 and record.end == 0.5 and record.meanGain == pytest.approx(0.0)


def test_a_network_whose_copy_fails_gets_no_runs(tmp_path):
    run, fakes = experiment(tmp_path, failing=("gnn0x8",))
    run.run()
    assert {Path(r.config.init).stem for r in fakes.trainer.calls} == {"gnn1x8h8"}
    assert "FAILED" in (tmp_path / "e" / "report.txt").read_text()


def test_it_resumes_where_it_stopped(tmp_path):
    run, _ = experiment(tmp_path)
    run.run()
    again, fakes = experiment(tmp_path)
    again.run()
    assert fakes.imitator.calls == [] and fakes.trainer.calls == []
    more, fakes = experiment(tmp_path, seeds=(0, 1, 2))
    more.run()
    assert fakes.imitator.calls == [] and [r.config.seed for r in fakes.trainer.calls] == [2, 2]


def test_every_run_is_measured_on_the_same_games(tmp_path):
    run, fakes = experiment(tmp_path)
    run.run()
    first, second = fakes.matches.jobs[:2], fakes.matches.jobs[2:4]
    assert [(j.jackSpec, j.games, j.seed) for j in first] == [(j.jackSpec, j.games, j.seed) for j in second]
    assert [j.seed for j in first] == [YARDSTICK_SEED, YARDSTICK_SEED + 10_000]
    assert first[0].policeSpec.endswith("gnn0x8.pt")  # the run's last checkpoint plays the police


def test_the_report_compares_the_networks_over_their_seeds(tmp_path):
    run, _ = experiment(tmp_path)
    run.run()
    report = run.writeReport()
    rows = {line.split()[0]: line for line in report.splitlines() if line.startswith("gnn")}
    assert list(rows) == ["gnn0x8", "gnn1x8h8"]
    assert "80% (85%) 55%" in rows["gnn0x8"] and "2/2" in rows["gnn0x8"]
    cells = rows["gnn1x8h8"].split()
    assert "60%" in cells and "-10" in cells and "75%" in cells  # start, end gain, a yardstick's mean
    assert "Y2: wander, 20 games" in report


def test_an_experiment_needs_distinct_networks_and_yardsticks():
    with pytest.raises(ValueError, match="twice"):
        config(networks=(NetworkSpec.parse("gnn0x8"), NetworkSpec.parse("gnn0x8")))
    with pytest.raises(ValueError, match="twice"):
        config(yardsticks=("evasive", "evasive"))


def test_the_repos_experiment_config_is_an_experiment():
    loaded = configOf(parseArgs(["--config", str(SERVER / "config" / "experiment.toml")]))
    assert loaded.side == Side.police and len(loaded.networks) == 8 and loaded.seeds == (0, 1, 2)
    assert NetworkSpec.parse("gnn2x64h64") in loaded.networks and loaded.envs == 6
