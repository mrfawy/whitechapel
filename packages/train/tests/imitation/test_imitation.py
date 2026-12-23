"""Imitation (train/imitation/, doc/rl-review.md R6.6, doc/imitation-learning.md):
behavioural cloning from the teacher's games, and DAgger's rounds on the network's own."""

import numpy as np
import pytest

from packages.train.tests.league.helpers import saveCheckpoint
from whitechapel.agents.checkpoint import Checkpoint
from whitechapel.agents.networks import NetworkSpec
from whitechapel.toy.cell_feature import CellFeature
from whitechapel.toy.toy import GAME
from whitechapel.toy.toy_board import DISTANCES
from whitechapel.toy.toy_side import ToySide
from whitechapel.train.imitation import imitate
from whitechapel.train.imitation.demonstrations import Demonstrations
from whitechapel.train.imitation.game_recorder import discountedReturns
from whitechapel.train.imitation.holdout_score import HoldoutScore
from whitechapel.train.imitation.imitation_result import ImitationResult
from whitechapel.train.imitation.imitation_stage import ImitationStage
from whitechapel.train.imitation.imitation_task import ImitationTask
from whitechapel.train.imitation.recording_plan import RecordingPlan
from whitechapel.train.imitation.shared_demonstrations import SharedDemonstrations
from whitechapel.train.imitation.student import Student, agreement

SMALL = NetworkSpec.of(hidden=8, layers=1)


def plan(
    side: ToySide, teacher: str, opponents: tuple[str, ...], *, player: str | None = None, **values
) -> RecordingPlan:
    """A recording of `teacher` (or `player`, labelled by the teacher): keep 1, seed 1, gamma 0.99 unless given."""
    settings = {"keep": 1.0, "gamma": 0.99, "seed": 1} | values
    return RecordingPlan(side, teacher, player or teacher, opponents, **settings)


def test_a_decisions_return_is_its_reward_and_the_discounted_ones_after_it():
    assert discountedReturns([0.1, 0.0, 1.0], 0.5) == pytest.approx([0.1 + 0.5 * 0.5, 0.5, 1.0])
    assert discountedReturns([], 0.9) == []


def test_the_recording_holds_the_teachers_legal_moves_and_is_the_same_for_a_seed():
    recording = plan(ToySide.chaser, "greedy", ("greedy",), keep=0.5, gamma=0.95)
    demos = Demonstrations.record(GAME, recording, 60)
    assert len(demos) == 60 and not demos.ownGames.any()  # the teacher's own games
    masks = demos.leaves[("action_mask",)]
    assert all(masks[i, a] == 1 for i, a in enumerate(demos.actions))  # every recorded move was legal
    assert any(leaf[:2] == ("observation", "privileged") for leaf in demos.leaves)  # the critic's hidden truth
    assert all(array.dtype == np.float16 for array in demos.leaves.values())
    again = Demonstrations.record(GAME, recording, 60)
    assert np.array_equal(demos.actions, again.actions) and np.array_equal(demos.returns, again.returns)


def test_the_recording_is_the_same_however_many_workers_play_it():
    recording = plan(ToySide.chaser, "greedy", ("greedy", "random"), keep=0.5)
    alone, together = Demonstrations.record(GAME, recording, 80), Demonstrations.record(GAME, recording, 80, workers=2)
    assert np.array_equal(alone.actions, together.actions) and np.array_equal(alone.returns, together.returns)
    assert all(np.array_equal(alone.leaves[leaf], together.leaves[leaf]) for leaf in alone.leaves)


def test_in_the_networks_own_games_the_labels_are_the_teachers_answers_on_its_positions():
    # a random chaser plays; the oracle (it goes straight for the runner) says what it would do
    demos = Demonstrations.record(GAME, plan(ToySide.chaser, "oracle", ("greedy",), player="random"), 60)
    assert demos.ownGames.all()
    cells, masks = demos.leaves[("observation", "cells")], demos.leaves[("action_mask",)]
    for row, label in enumerate(demos.actions):
        runner = int(np.argmax(cells[row, :, CellFeature.other]))
        legal = np.flatnonzero(masks[row])
        assert DISTANCES[label][runner] == min(DISTANCES[move][runner] for move in legal)


def test_an_imported_network_can_be_the_teacher_and_an_opponent(tmp_path):
    teacher = str(saveCheckpoint(tmp_path / "fast1" / "deploy" / "chaser.pt", ToySide.chaser))
    opponent = str(saveCheckpoint(tmp_path / "fast1" / "deploy" / "runner.pt", ToySide.runner))
    demos = Demonstrations.record(GAME, plan(ToySide.chaser, teacher, ("greedy", opponent), keep=0.5, seed=2), 40)
    masks = demos.leaves[("action_mask",)]
    assert len(demos) == 40 and all(masks[i, a] == 1 for i, a in enumerate(demos.actions))


def test_a_winning_teachers_moves_carry_the_win_in_their_returns():
    # the greedy runner gets home against a random chaser: every move's return holds the discounted +1
    demos = Demonstrations.record(GAME, plan(ToySide.runner, "greedy", ("random",), seed=3), 8)
    assert all(r > 0.5 for r in demos.returns)


def test_the_critic_learns_from_the_networks_own_games_once_there_are_any():
    teachers = Demonstrations.record(GAME, plan(ToySide.chaser, "oracle", ("greedy",)), 20)
    own = Demonstrations.record(GAME, plan(ToySide.chaser, "oracle", ("greedy",), player="random", seed=9), 30)
    assert teachers.judged.all()  # nothing else to learn from
    both = teachers + own
    assert len(both) == 50 and np.array_equal(both.judged, np.r_[np.zeros(20, bool), np.ones(30, bool)])


def test_split_and_batches_cover_every_decision_once():
    demos = Demonstrations.record(GAME, plan(ToySide.runner, "greedy", ("random",), seed=2), 40)
    training, holdout = demos.split(0.25, seed=0)
    assert (len(training), len(holdout)) == (30, 10)
    seen = [len(labels) for _, labels, _, _ in training.batches(8, np.random.default_rng(0))]
    assert seen == [8, 8, 8, 6]
    observations, _, _, judged = next(holdout.batches(4))
    assert observations["observation"]["cells"].dtype == np.float32 and observations["action_mask"].shape[0] == 4
    assert judged.all()


def test_imitation_trains_a_new_network_towards_the_teachers_moves(tmp_path):
    # enough decisions that its held-out tenth tells a real gain from noise (early stopping)
    stage = ImitationStage("imitate-greedy", "greedy", ("greedy",), decisions=1500, maxEpochs=12, evalGames=2)
    out = tmp_path / "runner" / "imitate-greedy.pt"
    network = NetworkSpec.of(hidden=32, layers=2)
    result = imitate.run(GAME, ImitationTask(stage, ToySide.runner, network, 5), out)
    trained = Checkpoint.load(out)
    assert trained.side == "runner" and trained.network == network and trained.meta["stage"] == "imitate-greedy"
    fresh = Demonstrations.record(GAME, plan(ToySide.runner, "greedy", ("greedy",), seed=777), 200)
    untrained = Checkpoint.new(GAME, ToySide.runner, network, {}).player(GAME)
    assert agreement(trained.player(GAME), fresh) > agreement(untrained, fresh) + 0.2
    assert 0.0 <= result.rate <= 1.0 and 0.0 <= result.teacherRate <= 1.0 and result.agreement > 0.3


@pytest.mark.slow  # three rounds of recording and training
def test_dagger_rounds_train_on_the_networks_own_positions_too(tmp_path):
    stage = ImitationStage(
        "imitate-oracle", "oracle", ("greedy",), decisions=400, maxEpochs=12, evalGames=2, maxRounds=3
    )
    out = tmp_path / "chaser" / "imitate-oracle.pt"
    network = NetworkSpec.of(hidden=32, layers=2)
    result = imitate.run(GAME, ImitationTask(stage, ToySide.chaser, network, 5), out)
    trained = Checkpoint.load(out)
    assert trained.meta["rounds"] == 3 and trained.meta["decisions"] == 3 * 400  # each round's decisions, all kept
    assert not (tmp_path / "chaser" / "imitate-oracle-student.pt").exists()  # the rounds' student, gone
    # judged on the network's own positions: the oracle's answers there
    own = Demonstrations.record(GAME, plan(ToySide.chaser, "oracle", ("greedy",), player=str(out), seed=555), 200)
    untrained = Checkpoint.new(GAME, ToySide.chaser, network, {}).player(GAME)
    assert agreement(trained.player(GAME), own) > agreement(untrained, own) + 0.2 and result.agreement > 0.8


def test_an_interrupted_imitation_leaves_no_network_that_looks_finished(tmp_path):
    # round 2 fails while recording (its opponent doesn't exist): the warm-up's network must not be
    # there, or a resumed warm-up would take a half-trained network for its result
    first = Demonstrations.record(GAME, plan(ToySide.chaser, "oracle", ("greedy",)), 40)
    stage = ImitationStage("broken", "oracle", ("no-such-runner",), decisions=40, maxEpochs=1, evalGames=2, maxRounds=2)
    out = tmp_path / "chaser.pt"
    with pytest.raises(ValueError, match="no-such-runner"):
        imitate.learn(GAME, ImitationTask(stage, ToySide.chaser, SMALL, 5), out, first)
    assert not out.exists()


def test_a_held_out_score_improves_only_beyond_noise_decision_by_decision():
    rng = np.random.default_rng(0)
    agreed, errors = rng.random(400) < 0.6, rng.random(400) * 0.4
    best = HoldoutScore(agreed, errors)
    fixed = agreed.copy()
    fixed[np.flatnonzero(~agreed)[:40]] = True  # 40 more decisions agreed, none lost
    assert HoldoutScore(fixed, errors).improvesOn(best)  # agrees more
    assert HoldoutScore(agreed, errors * 0.8).improvesOn(best)  # judges better
    churn = agreed.copy()
    churn[np.flatnonzero(~agreed)[:20]], churn[np.flatnonzero(agreed)[:18]] = True, False  # +20, -18: noise
    assert not HoldoutScore(churn, errors).improvesOn(best)
    better = best.bestOf(HoldoutScore(fixed, errors * 1.5))
    assert better.agreement.value == fixed.mean() and better.valueLoss == pytest.approx(errors.mean())


@pytest.mark.slow  # rounds of recording and training
def test_the_rounds_and_their_epochs_stop_once_they_gain_nothing_beyond_noise(tmp_path):
    # the toy's oracle is easy to copy: far fewer rounds and epochs than the caps allow
    stage = ImitationStage(
        "imitate-oracle", "oracle", ("greedy",), decisions=400, maxEpochs=40, evalGames=2, maxRounds=8
    )
    out = tmp_path / "chaser.pt"
    imitate.run(GAME, ImitationTask(stage, ToySide.chaser, NetworkSpec.of(hidden=32, layers=2), 5), out)
    meta = Checkpoint.load(out).meta
    assert 3 <= meta["rounds"] < 8 and len(meta["epochs"]) == meta["rounds"]  # round 3 is the first compared
    assert all(1 <= epochs < 40 for epochs in meta["epochs"])


def test_an_imitation_has_at_least_one_round():
    with pytest.raises(ValueError, match="at least one round"):
        ImitationStage("none", "greedy", ("greedy",), 10, maxRounds=0)


def test_an_imitation_passes_at_its_share_of_the_teachers_rate():
    assert ImitationResult(rate=0.4, teacherRate=0.5, agreement=0.7, passShare=0.8).passed
    assert not ImitationResult(rate=0.39, teacherRate=0.5, agreement=0.9, passShare=0.8).passed


def test_networks_compared_copy_the_same_recording_made_once(tmp_path):
    recorded, learned = [], []

    def record(game, stage, side, seed):
        recorded.append((stage.name, side, seed))
        return Demonstrations({}, np.zeros(0, dtype=np.int64), np.zeros(0), np.zeros(0, dtype=bool))

    def learn(game, task, out, demonstrations):
        learned.append((task.network.name, demonstrations))
        return ImitationResult(0.5, 0.5, 0.5, 0.8)

    shared = SharedDemonstrations(record, learn)
    runner, chaser = ImitationStage("a", "greedy", ("random",), 10), ImitationStage("b", "greedy", ("random",), 10)
    for network in (NetworkSpec.of(layers=1), NetworkSpec.of(layers=2)):
        shared(GAME, ImitationTask(runner, ToySide.runner, network, 0), tmp_path / "x.pt")
    shared(GAME, ImitationTask(chaser, ToySide.chaser, NetworkSpec.of(layers=1), 0), tmp_path / "y.pt")
    assert recorded == [("a", ToySide.runner, 0), ("b", ToySide.chaser, 0)]
    assert [name for name, _ in learned] == ["gnn1x64", "gnn2x64", "gnn1x64"]
    assert learned[0][1] is learned[1][1] and learned[2][1] is not learned[0][1]


STAGE = ImitationStage("imitate-greedy", "greedy", ("greedy",), decisions=400, maxEpochs=1, evalGames=2)
HEADS = NetworkSpec.of("gnn", hidden=16, layers=1, auxiliary=True)


def test_a_student_with_auxiliary_heads_learns_their_targets_alongside_the_moves():
    # the toy chaser declares the runner's home as its target (toy/toy_graph.py): the recording's truth teaches it
    recording = Demonstrations.record(GAME, plan(ToySide.chaser, "greedy", ("greedy",), seed=3), 400)
    student = Student(GAME, ImitationTask(STAGE, ToySide.chaser, HEADS, 5))
    first = student.trainEpoch(recording)
    last = first
    for _ in range(6):
        last = student.trainEpoch(recording)
    assert set(first.auxiliary) == {"home"} and last.auxiliary["home"] < first.auxiliary["home"]
    assert "home one of" in last.line()


def test_a_student_without_heads_trains_without_them():
    recording = Demonstrations.record(GAME, plan(ToySide.chaser, "greedy", ("greedy",), seed=3), 200)
    losses = Student(GAME, ImitationTask(STAGE, ToySide.chaser, SMALL, 5)).trainEpoch(recording)
    assert losses.auxiliary == {} and losses.move > 0
