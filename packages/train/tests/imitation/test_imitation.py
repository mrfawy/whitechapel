"""Imitation of the sensible bots (train/imitation/, doc/rl-review.md R6.6)."""

import numpy as np
import pytest

from packages.train.tests.league.helpers import saveCheckpoint
from whitechapel.agents.checkpoint import Checkpoint
from whitechapel.agents.networks import NetworkSpec
from whitechapel.toy.toy import GAME
from whitechapel.toy.toy_side import ToySide
from whitechapel.train.imitation import imitate
from whitechapel.train.imitation.demonstrations import Demonstrations, discountedReturns
from whitechapel.train.imitation.imitation_result import ImitationResult
from whitechapel.train.imitation.imitation_stage import ImitationStage
from whitechapel.train.imitation.imitation_task import ImitationTask
from whitechapel.train.imitation.shared_demonstrations import SharedDemonstrations

SMALL = NetworkSpec.of(hidden=8, layers=1)


def test_a_decisions_return_is_its_reward_and_the_discounted_ones_after_it():
    assert discountedReturns([0.1, 0.0, 1.0], 0.5) == pytest.approx([0.1 + 0.5 * 0.5, 0.5, 1.0])
    assert discountedReturns([], 0.9) == []


def test_the_recording_holds_the_teachers_legal_moves_and_is_the_same_for_a_seed():
    demos = Demonstrations.record(
        GAME, ToySide.chaser, ImitationStage("recording", "greedy", ("greedy",), decisions=60, keep=0.5), 1, 0.95
    )
    assert len(demos) == 60
    masks = demos.leaves[("action_mask",)]
    assert all(masks[i, a] == 1 for i, a in enumerate(demos.actions))  # every recorded move was legal
    assert any(leaf[:2] == ("observation", "privileged") for leaf in demos.leaves)  # the critic's hidden truth
    assert all(array.dtype == np.float16 for array in demos.leaves.values())
    again = Demonstrations.record(
        GAME, ToySide.chaser, ImitationStage("recording", "greedy", ("greedy",), decisions=60, keep=0.5), 1, 0.95
    )
    assert np.array_equal(demos.actions, again.actions) and np.array_equal(demos.returns, again.returns)


def test_an_imported_network_can_be_the_teacher_and_an_opponent(tmp_path):
    teacher = str(saveCheckpoint(tmp_path / "fast1" / "deploy" / "chaser.pt", ToySide.chaser))
    opponent = str(saveCheckpoint(tmp_path / "fast1" / "deploy" / "runner.pt", ToySide.runner))
    demos = Demonstrations.record(
        GAME, ToySide.chaser, ImitationStage("recording", teacher, ("greedy", opponent), 40, keep=0.5), 2, 0.95
    )
    masks = demos.leaves[("action_mask",)]
    assert len(demos) == 40 and all(masks[i, a] == 1 for i, a in enumerate(demos.actions))


def test_a_winning_teachers_moves_carry_the_win_in_their_returns():
    # the greedy runner gets home against a random chaser: every move's return holds the discounted +1
    demos = Demonstrations.record(GAME, ToySide.runner, ImitationStage("recording", "greedy", ("random",), 8), 3, 0.99)
    assert all(r > 0.5 for r in demos.returns)


def test_split_and_batches_cover_every_decision_once():
    demos = Demonstrations.record(GAME, ToySide.runner, ImitationStage("recording", "greedy", ("random",), 40), 2, 0.99)
    training, holdout = demos.split(0.25, seed=0)
    assert (len(training), len(holdout)) == (30, 10)
    seen = [len(actions) for _, actions, _ in training.batches(8, np.random.default_rng(0))]
    assert seen == [8, 8, 8, 6]
    observations, actions, returns = next(holdout.batches(4))
    assert observations["observation"]["cells"].dtype == np.float32 and observations["action_mask"].shape[0] == 4


def test_imitation_trains_a_new_network_towards_the_teachers_moves(tmp_path):
    stage = ImitationStage("imitate-greedy", "greedy", ("greedy",), decisions=600, epochs=12, evalGames=2)
    out = tmp_path / "runner" / "imitate-greedy.pt"
    network = NetworkSpec.of(hidden=32, layers=2)
    result = imitate.run(GAME, ImitationTask(stage, ToySide.runner, network, 5), out)
    trained = Checkpoint.load(out)
    assert trained.side == "runner" and trained.network == network and trained.meta["stage"] == "imitate-greedy"
    fresh = Demonstrations.record(
        GAME, ToySide.runner, ImitationStage("recording", "greedy", ("greedy",), 200), 777, 0.99
    )
    untrained = Checkpoint.new(GAME, ToySide.runner, network, {}).player(GAME)
    assert imitate.agreement(trained.player(GAME), fresh) > imitate.agreement(untrained, fresh) + 0.2
    assert 0.0 <= result.rate <= 1.0 and 0.0 <= result.teacherRate <= 1.0 and result.agreement > 0.3


def test_an_imitation_passes_at_its_share_of_the_teachers_rate():
    assert ImitationResult(rate=0.4, teacherRate=0.5, agreement=0.7, passShare=0.8).passed
    assert not ImitationResult(rate=0.39, teacherRate=0.5, agreement=0.9, passShare=0.8).passed


def test_networks_compared_copy_the_same_recording_made_once(tmp_path):
    recorded, learned = [], []

    def record(game, stage, side, seed):
        recorded.append((stage.name, side, seed))
        return Demonstrations({}, np.zeros(0, dtype=np.int64), np.zeros(0))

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
