"""Imitation (train/imitation/):
behavioural cloning from the teacher's games, and DAgger's rounds on the network's own."""

from pathlib import Path

import numpy as np
import pytest
import torch

from packages.train.tests.league.helpers import saveCheckpoint
from thoth.agents.checkpoint import Checkpoint
from thoth.agents.networks import NetworkSpec
from thoth.core.returns import discountedReturns
from thoth.train.imitate_config import ImitateConfig
from thoth.train.imitation import imitate
from thoth.train.imitation.demonstrations import Demonstrations
from thoth.train.imitation.holdout_score import HoldoutScore
from thoth.train.imitation.imitation_result import ImitationResult
from thoth.train.imitation.imitation_stage import ImitationStage
from thoth.train.imitation.imitation_task import ImitationTask
from thoth.train.imitation.recording_plan import RecordingPlan
from thoth.train.imitation.round_evaluation import RoundEvaluation
from thoth.train.imitation.student import Student, agreement
from thoth.train.objective import Objective
from thoth.train.train_config import TrainConfig
from thoth.train.weighted_opponent import WeightedOpponent
from thoth.train.win_record import WinRecord
from toychase.cell_feature import CellFeature
from toychase.toy import GAME
from toychase.toy_board import DISTANCES
from toychase.toy_rewards import ToyRewards
from toychase.toy_side import ToySide

SMALL = NetworkSpec.of(hidden=8, layers=1)


def plan(
    side: ToySide, teacher: str, opponents: tuple[str, ...], *, player: str | None = None, **values
) -> RecordingPlan:
    """A recording of `teacher` (or `player`, labelled by it): keep 1, seed 1, the game's rewards unless given."""
    settings = {"keep": 1.0, "seed": 1} | values
    return RecordingPlan(side, teacher, player or teacher, opponents, **settings)


EVAL_GAMES = 1000  # a stand-in evaluation's games: enough that 10 points is a gain beyond noise


class SavedRounds:
    """Stands in for an imitate run's outputs (ImitationRun.roundDone): the
    start network (round-0.pt) and each round's saved in `folder`, their
    records kept, each evaluated at the next of `rates` (the last one again
    once they run out)."""

    def __init__(self, task: ImitationTask, folder: Path, rates: tuple[float, ...]):
        self.task, self.folder, self.rates, self.metas = task, folder, rates, []

    def __call__(self, student: Student, meta: dict) -> RoundEvaluation:
        path = self.folder / f"round-{len(self.metas)}.pt"
        Checkpoint.of(self.task.side, self.task.network, student.actor, student.critic, meta).save(path)
        rate = self.rates[min(len(self.metas), len(self.rates) - 1)]
        self.metas.append(meta)
        return RoundEvaluation(path, WinRecord(rate * EVAL_GAMES, EVAL_GAMES))


def learned(
    task: ImitationTask, folder: Path, rates: tuple[float, ...] = (0.5,)
) -> tuple[ImitationResult, SavedRounds]:
    """The task's imitation from its teacher's recording, every round saved in
    `folder` and evaluated at `rates` (by default, none gains on the start)."""
    rounds = SavedRounds(task, folder, rates)
    return imitate.learn(GAME, task, imitate.record(GAME, task), rounds), rounds


def test_a_decisions_return_is_its_reward_and_the_discounted_ones_after_it():
    assert discountedReturns([0.1, 0.0, 1.0], 0.5) == pytest.approx([0.1 + 0.5 * 0.5, 0.5, 1.0])
    assert discountedReturns([], 0.9) == []


def test_the_recording_holds_the_teachers_legal_moves_and_is_the_same_for_a_seed():
    recording = plan(ToySide.chaser, "greedy", ("greedy",), keep=0.5, rewards=ToyRewards(gammaChaser=0.9))
    demos = Demonstrations.record(GAME, recording, 60)
    assert len(demos) == 60 and not demos.ownGames.any()  # the teacher's own games
    masks = demos.leaves[("action_mask",)]
    assert all(masks[i, a] == 1 for i, a in enumerate(demos.actions))  # every recorded move was legal
    assert any(leaf[:2] == ("critic", "privileged") for leaf in demos.leaves)  # the critic's hidden truth
    assert all(array.dtype == np.float16 for array in demos.leaves.values())
    again = Demonstrations.record(GAME, recording, 60)
    assert np.array_equal(demos.actions, again.actions) and np.array_equal(demos.returns, again.returns)


def test_the_recording_is_the_same_however_many_workers_play_it():
    recording = plan(ToySide.chaser, "greedy", ("greedy", "random"), keep=0.5)
    alone, together = Demonstrations.record(GAME, recording, 80), Demonstrations.record(GAME, recording, 80, workers=2)
    assert np.array_equal(alone.actions, together.actions) and np.array_equal(alone.returns, together.returns)
    assert all(np.array_equal(alone.leaves[leaf], together.leaves[leaf]) for leaf in alone.leaves)


def test_in_the_networks_own_games_the_labels_are_the_teachers_answers_on_its_positions():
    # a random chaser plays; the cheater (it goes straight for the runner) says what it would do
    demos = Demonstrations.record(GAME, plan(ToySide.chaser, "cheater", ("greedy",), player="random"), 60)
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
    teachers = Demonstrations.record(GAME, plan(ToySide.chaser, "cheater", ("greedy",)), 20)
    own = Demonstrations.record(GAME, plan(ToySide.chaser, "cheater", ("greedy",), player="random", seed=9), 30)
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


def test_a_recordings_returns_follow_the_runs_rewards():
    # the greedy runner's moves home: a smaller discount leaves less of the win in the earlier ones
    played = plan(ToySide.runner, "greedy", ("random",), seed=3)
    discounted = plan(ToySide.runner, "greedy", ("random",), seed=3, rewards=ToyRewards(gammaRunner=0.5))
    usual, lower = Demonstrations.record(GAME, played, 8).returns, Demonstrations.record(GAME, discounted, 8).returns
    assert all(low <= high for low, high in zip(lower, usual, strict=True)) and lower.sum() < usual.sum()


def test_imitation_trains_a_new_network_towards_the_teachers_moves(tmp_path):
    # enough decisions that its held-out tenth tells a real gain from noise (early stopping)
    stage = ImitationStage("imitate-greedy", "greedy", ("greedy",), decisions=1500, patience=1)
    network = NetworkSpec.of(hidden=32, layers=2)
    result, rounds = learned(ImitationTask(stage, ToySide.runner, network, 5), tmp_path)
    trained = Checkpoint.load(tmp_path / "round-1.pt")
    assert trained.side == "runner" and trained.network == network and trained.meta["stage"] == "imitate-greedy"
    fresh = Demonstrations.record(GAME, plan(ToySide.runner, "greedy", ("greedy",), seed=777), 200)
    untrained = Checkpoint.new(GAME, ToySide.runner, network, {}).player(GAME)
    assert agreement(trained.player(GAME), fresh) > agreement(untrained, fresh) + 0.2
    assert result.agreement > 0.3  # its one round: no gain on the start network, and a patience of 1
    assert [meta["rounds"] for meta in rounds.metas] == [0, 1]


def test_an_imitate_runs_task_is_its_sides_teacher_against_its_training_opponents(tmp_path):
    start = saveCheckpoint(tmp_path / "chaser.pt", ToySide.chaser, hidden=8, layers=1)
    config = TrainConfig(
        side=ToySide.chaser,
        objective=Objective.imitate,
        trainingOpponents=(WeightedOpponent("greedy"), WeightedOpponent("random")),
        seed=9,
        envs=3,
        start=str(start),
        imitate=ImitateConfig(teacher="cheater", patience=4),
    )
    task = ImitationTask.of(GAME, config)
    recording = GAME.warmUp(ToySide.chaser)  # how much the game says to record
    assert task.stage == ImitationStage(
        "imitate-cheater", "cheater", ("greedy", "random"), recording.decisions, keep=recording.keep, patience=4
    )
    assert (task.side, task.seed, task.workers, task.start) == (ToySide.chaser, 9, 3, str(start))
    assert task.network == NetworkSpec.of("gnn", hidden=8, layers=1)  # the start's shape
    student = Student(GAME, task)
    assert all(torch.equal(student.actor.state_dict()[k].cpu(), v) for k, v in Checkpoint.load(start).actor.items())


@pytest.mark.slow  # three rounds of recording and training
def test_dagger_rounds_train_on_the_networks_own_positions_too(tmp_path):
    stage = ImitationStage("imitate-cheater", "cheater", ("greedy",), decisions=400, patience=1)
    network = NetworkSpec.of(hidden=32, layers=2)
    result, rounds = learned(ImitationTask(stage, ToySide.chaser, network, 5), tmp_path, (0.1, 0.3, 0.5, 0.7, 0.7))
    last = tmp_path / "round-4.pt"
    meta = Checkpoint.load(last).meta
    assert meta["rounds"] == 4 and meta["decisions"] == 4 * 400  # each round's decisions, all kept
    assert [meta["decisions"] for meta in rounds.metas] == [0, 400, 800, 1200, 1600]  # every round saved, then played
    # judged on the network's own positions: the cheater's answers there
    own = Demonstrations.record(GAME, plan(ToySide.chaser, "cheater", ("greedy",), player=str(last), seed=555), 200)
    untrained = Checkpoint.new(GAME, ToySide.chaser, network, {}).player(GAME)
    assert agreement(Checkpoint.load(last).player(GAME), own) > agreement(untrained, own) + 0.2
    assert result.agreement > 0.8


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


def test_the_rounds_go_on_while_they_gain_and_stop_once_patience_rounds_in_a_row_gain_nothing(tmp_path):
    stage = ImitationStage("imitate-greedy", "greedy", ("greedy",), decisions=60, patience=2)
    # the start, then rounds 1 to 5: a gain, none, a gain over the last gain (10 points), none, none
    rates = (0.1, 0.5, 0.52, 0.6, 0.62, 0.58)
    result, rounds = learned(ImitationTask(stage, ToySide.chaser, SMALL, 5), tmp_path, rates)
    assert [meta["rounds"] for meta in rounds.metas] == [0, 1, 2, 3, 4, 5]
    assert result.stopped == "no progress since 180 decisions: 2 evaluations in a row without a gain beyond noise"


def test_the_start_network_is_evaluated_before_the_first_round_and_is_what_round_1_must_beat(tmp_path):
    stage = ImitationStage("imitate-greedy", "greedy", ("greedy",), decisions=60, patience=1)
    _, rounds = learned(ImitationTask(stage, ToySide.chaser, SMALL, 5), tmp_path, (0.5, 0.52))
    assert [(meta["rounds"], meta["decisions"]) for meta in rounds.metas] == [(0, 0), (1, 60)]  # no gain: one round


@pytest.mark.slow  # a round of recording and training
def test_a_rounds_epochs_go_on_until_two_in_a_row_gain_nothing_beyond_noise(tmp_path):
    # the toy's cheater is easy to copy: its epochs end once the held-out decisions stop improving
    stage = ImitationStage("imitate-cheater", "cheater", ("greedy",), decisions=400, patience=1)
    _, rounds = learned(ImitationTask(stage, ToySide.chaser, NetworkSpec.of(hidden=32, layers=2), 5), tmp_path)
    assert rounds.metas[-1]["epochs"][0] >= 1 + imitate.EPOCH_PATIENCE  # the first sets the best, then 2 without


def test_an_imitations_rounds_stop_on_a_patience_of_at_least_1():
    with pytest.raises(ValueError, match="a patience of at least 1"):
        ImitationStage("none", "greedy", ("greedy",), 10, patience=0)
    with pytest.raises(ValueError, match="a patience of at least 1"):
        ImitateConfig(teacher="greedy", patience=0)


STAGE = ImitationStage("imitate-greedy", "greedy", ("greedy",), decisions=400)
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
