"""A training run's curves (train/diagnostics/training_curves.py, doc/diagnostics.md):
TensorBoard's training-time signals early against late, and its first and last
evaluation from its own record."""

from contextlib import ExitStack

import pytest
from torch.utils.tensorboard import SummaryWriter

from whitechapel.agents.checkpoint import Checkpoint
from whitechapel.agents.networks import NetworkSpec
from whitechapel.core.episode_end import EpisodeEnd
from whitechapel.toy.toy import GAME
from whitechapel.toy.toy_game import CATCH
from whitechapel.toy.toy_side import ToySide
from whitechapel.train import paths
from whitechapel.train.diagnostics.training_curves import ENTROPY, TrainingCurves
from whitechapel.train.evaluation import Evaluation
from whitechapel.train.run_outputs import LAST, RunOutputs, runEvaluations
from whitechapel.train.tally import Tally
from whitechapel.train.train_config import TrainConfig
from whitechapel.train.train_request import TrainRequest
from whitechapel.train.weighted_opponent import WeightedOpponent
from whitechapel.train.win_record import WinRecord


def test_a_runs_curves_are_its_first_and_last_quarter_and_its_first_and_last_evaluation(tmp_path):
    writer = SummaryWriter(str(tmp_path / "run"))
    for step, value in enumerate([1.0, 1.0, 0.8, 0.8, 0.6, 0.6, 0.5, 0.5]):
        writer.add_scalar(ENTROPY, value, step)
    writer.add_scalar("eval/win_rate", 0.9, 0)  # not read: the run's own record of its evaluations is
    writer.close()
    evaluations = [Evaluation(0, {"random": WinRecord(3, 10)}), Evaluation(8, {"random": WinRecord(6, 10)})]
    curves = TrainingCurves.read(tmp_path / "run", evaluations)
    assert curves.entropy == pytest.approx((1.0, 0.5)) and curves.evaluations == pytest.approx((0.3, 0.6))
    assert curves.criticLoss is None and curves.returns is None  # not logged
    assert TrainingCurves.read(tmp_path / "nothing", []) == TrainingCurves(None, None, None, None)


def test_a_run_measured_by_another_metric_shows_its_evaluations_by_it(tmp_path, monkeypatch):
    # the chaser's run measured by catches: its record holds them, whatever TensorBoard's tags are called
    monkeypatch.setattr(paths, "TB_LOGS", tmp_path / "tb")
    config = TrainConfig(side=ToySide.chaser, metric=CATCH, seed=0, trainingOpponents=(WeightedOpponent("greedy"),))
    request = TrainRequest(game=GAME, config=config, checkpoints=tmp_path / "checkpoints")
    actor, critic = Checkpoint.new(GAME, ToySide.chaser, NetworkSpec.of("mlp", hidden=8), {}).networks(GAME)
    with ExitStack() as resources:
        outputs = RunOutputs.open(resources, request, NetworkSpec.of("mlp", hidden=8), "catches")
        log = outputs.evaluations(baseline=0.1)
        for decisions, catches in ((0, 1), (512, 3)):
            log.record(decisions, [_tally(catches, games=4)])
            outputs.save(LAST, (actor, critic), log)
    evaluations = runEvaluations(outputs.folder / LAST)
    assert [evaluation.decisions for evaluation in evaluations] == [0, 512]
    curves = TrainingCurves.read(tmp_path / "tb" / "catches", evaluations)
    assert curves.evaluations == pytest.approx((0.25, 0.75))


def _tally(catches: int, games: int) -> Tally:
    """An evaluation's games against the greedy runner: `catches` of them the chaser's catches."""
    tally = Tally()
    for game in range(games):
        caught = game < catches
        tally.add(EpisodeEnd(ToySide.chaser, frozenset({CATCH})) if caught else EpisodeEnd(ToySide.runner))
    return tally
