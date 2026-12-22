"""A training run's diagnosis (train/diagnostics/, doc/stalled-learning.md)."""

import pytest
import torch
from torch.utils.tensorboard import SummaryWriter

from packages.train.tests.league.helpers import saveCheckpoint
from whitechapel.toy.toy import CHASERS, CONNECT_FOUR, GAME, PLAYERS, RUNNERS
from whitechapel.train.diagnostics.probe_job import ProbeJob
from whitechapel.train.diagnostics.run_diagnosis import RunDiagnosis
from whitechapel.train.diagnostics.run_probe import probe
from whitechapel.train.diagnostics.training_curves import ENTROPY, EVALUATIONS, TrainingCurves


def test_a_runs_curves_are_its_first_and_last_quarter_and_its_first_and_last_evaluation(tmp_path):
    writer = SummaryWriter(str(tmp_path / "run"))
    for step, value in enumerate([1.0, 1.0, 0.8, 0.8, 0.6, 0.6, 0.5, 0.5]):
        writer.add_scalar(ENTROPY, value, step)
    writer.add_scalar(EVALUATIONS, 0.3, 0)
    writer.add_scalar(EVALUATIONS, 0.6, 8)
    writer.close()
    curves = TrainingCurves.read(tmp_path / "run")
    assert curves.entropy == pytest.approx((1.0, 0.5)) and curves.evaluations == pytest.approx((0.3, 0.6))
    assert curves.criticLoss is None and curves.returns is None  # not logged
    assert TrainingCurves.read(tmp_path / "nothing") == TrainingCurves(None, None, None, None)


def test_a_run_that_didnt_move_its_policy_shows_no_change(tmp_path):
    network = str(saveCheckpoint(tmp_path / "chaser.pt", CHASERS))
    result = probe(GAME, ProbeJob(CHASERS, network, network, ("greedy", "random"), (0.5, 0.5), 4, 7))
    assert result.games == 4 and result.decisions > 0
    assert result.changed == 0.0 and result.klFromStart == pytest.approx(0.0, abs=1e-9)
    assert set(result.kinds) == {"move"} and result.kinds["move"] == pytest.approx(result.decisions / 4)
    assert 0.0 <= result.winRate <= 1.0 and result.entropy > 0
    assert result.outcome == pytest.approx(2 * result.winRate - 1)  # the toy's outcome is +-1, its shaping apart


def test_two_different_networks_show_how_far_the_policy_moved(tmp_path):
    torch.manual_seed(0)  # the two networks' random weights, the same whatever ran before
    start = str(saveCheckpoint(tmp_path / "start" / "runner.pt", RUNNERS, hidden=8))
    end = str(saveCheckpoint(tmp_path / "end" / "runner.pt", RUNNERS, hidden=16))
    result = probe(GAME, ProbeJob(RUNNERS, start, end, ("random",), (1.0,), 8, 7))
    assert result.decisions >= 20 and result.changed > 0 and result.klFromStart > 0


def test_a_diagnosis_is_kept_and_read_back(tmp_path):
    network = str(saveCheckpoint(tmp_path / "chaser.pt", CHASERS))
    diagnosis = RunDiagnosis(
        "run-1",
        CHASERS.name,
        "main",
        2,
        TrainingCurves((0.9, 0.7), None, (0.1, 0.3), (0.4, 0.5)),
        probe(GAME, ProbeJob(CHASERS, network, network, ("greedy",), (1.0,), 2, 3)),
    )
    diagnosis.save(tmp_path / "diagnosis.json")
    assert RunDiagnosis.load(tmp_path / "diagnosis.json") == diagnosis


def test_a_symmetric_populations_run_is_probed_from_both_seats(tmp_path):
    network = str(saveCheckpoint(tmp_path / "player.pt", PLAYERS, game=CONNECT_FOUR))
    result = probe(CONNECT_FOUR, ProbeJob(PLAYERS, network, network, ("random",), (1.0,), 4, 7))
    assert result.games == 4 and result.decisions > 0 and set(result.kinds) == {"drop"}
    assert result.changed == 0.0 and 0.0 <= result.winRate <= 1.0
