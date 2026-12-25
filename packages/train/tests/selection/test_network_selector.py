"""The network selector (train/selection/network_selector.py): one candidate per
actor shape, each warmed up alike from one recording of the teacher when the
shared run names one, then trained from its warm-up; without a teacher, each
trained from a new network."""

from dataclasses import replace

import pytest

from packages.train.tests.selection.helpers import NETWORKS, FakeRecorder, FakeTrainer, loaded
from thoth.agents.networks import NetworkSpec
from thoth.train.imitation.shared_demonstrations import SharedDemonstrations
from thoth.train.objective import Objective


def selectionOf(tmp_path, *flags, trainer=None, recorder=None):
    trainer, recorder = trainer or FakeTrainer(), recorder or FakeRecorder()
    preparer = SharedDemonstrations(record=recorder, trainer=trainer)
    return loaded(tmp_path, NETWORKS, *flags, trainer=trainer, preparer=preparer), trainer, recorder


def test_each_value_is_an_actor_shape_labelled_by_its_networks_name(tmp_path):
    selection, _, _ = selectionOf(tmp_path)
    assert selection.labels == ("gnn1x8", "gnn2x8")
    assert [c.run.network for c in selection.candidates] == [
        NetworkSpec.of("gnn", layers=1, hidden=8),
        NetworkSpec.of("gnn", layers=2, hidden=8),
    ]


def test_the_critic_follows_the_actor_unless_the_shared_run_says_otherwise(tmp_path):
    selection, _, _ = selectionOf(tmp_path, "--runner-critic-hidden", "4", "--baseline", "gnn1x8+gnn1x4")
    assert selection.labels == ("gnn1x8+gnn1x4", "gnn2x8+gnn2x4")


def test_every_candidate_is_warmed_up_alike_from_one_recording_then_trained_from_its_warm_up(tmp_path):
    selection, trainer, recorder = selectionOf(tmp_path)
    report = selection.run()
    assert len(recorder.tasks) == 1  # the teacher recorded once, for every candidate
    warmUps, trials = trainer.runs(Objective.imitate), trainer.runs(Objective.ppo)
    assert [run.runLabel for run in warmUps] == ["runner-networks-gnn1x8-warm-up", "runner-networks-gnn2x8-warm-up"]
    first, second = warmUps
    assert replace(second, network=first.network, runLabel=first.runLabel) == first  # alike but for the network
    assert first.imitate.teacher == "greedy" and [o.spec for o in first.trainingOpponents] == ["greedy"]
    for warmUp, trial in zip(warmUps, trials, strict=True):
        assert trial.network is None and trial.start == str(
            tmp_path / "runner-networks" / "runs" / warmUp.runLabel / "last.pt"
        )
        assert trial.seed == warmUp.seed
    assert "  warm-up: run runner-networks-gnn1x8-warm-up, 1 minutes, its rate 40%, its teacher's 50%" in report


def test_a_resumed_selection_neither_warms_up_nor_trains_a_finished_candidate_again(tmp_path):
    broken, _, _ = selectionOf(tmp_path, trainer=FakeTrainer(failAfter=3))  # both warm-ups, then one trial
    with pytest.raises(RuntimeError, match="went down"):
        broken.run()
    resumed, trainer, recorder = selectionOf(tmp_path)
    resumed.run()
    assert recorder.tasks == [] and [run.runLabel for run in trainer.runs(Objective.ppo)] == ["runner-networks-gnn2x8"]
    assert trainer.runs(Objective.imitate) == []


def test_without_a_teacher_no_candidate_is_warmed_up_and_each_trains_from_a_new_network(tmp_path):
    trainer, recorder = FakeTrainer(), FakeRecorder()
    preparer = SharedDemonstrations(record=recorder, trainer=trainer)
    selection = loaded(tmp_path, NETWORKS.replace('teacher = "greedy"', ""), trainer=trainer, preparer=preparer)
    assert all(candidate.preparation is None for candidate in selection.candidates)
    report = selection.run()
    assert recorder.tasks == [] and trainer.runs(Objective.imitate) == []
    trials = trainer.runs(Objective.ppo)
    assert [trial.network for trial in trials] == [c.run.network for c in selection.candidates]
    assert all(trial.start is None for trial in trials)
    assert "warm-up" not in report


def test_a_start_or_an_actor_key_in_the_shared_run_is_refused_at_load(tmp_path):
    with pytest.raises(ValueError, match=r"give the shared run no \[runner\] start"):
        selectionOf(tmp_path, "--runner-start", "a.pt")
    with pytest.raises(ValueError, match=r"a network selection sets \[runner.actor\] for each candidate"):
        selectionOf(tmp_path, "--runner-actor-hidden", "16")


def test_a_value_that_is_no_actor_table_is_refused_at_load(tmp_path):
    with pytest.raises(ValueError, match=r"\[runner.actor\] has no width"):
        selectionOf(tmp_path, "--values", '{"net": "gnn", "width": 8}', '{"net": "gnn"}')
    with pytest.raises(ValueError, match="invalid int value"):
        selectionOf(tmp_path, "--values", '{"net": "gnn", "layers": "two"}', '{"net": "gnn"}')
    with pytest.raises(ValueError, match="a network value is a table"):
        selectionOf(tmp_path, "--values", "gnn", '{"net": "gnn"}')
