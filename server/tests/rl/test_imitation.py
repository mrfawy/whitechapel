"""Imitation of the sensible bots (training/imitation/, doc/rl-review.md R6.6)."""

from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("tianshou")  # needs the train group

from rl.checkpoint import Checkpoint
from rl.networks import NetworkSpec
from rl.side import Side
from tests.rl.curriculum_fakes import StageTrainer
from training.curriculum import __main__ as cli
from training.curriculum.curriculum import Curriculum
from training.curriculum.progress import warmupProgress
from training.curriculum.stages import IMITATION, PLANS
from training.imitation import imitate
from training.imitation.demonstrations import Demonstrations, discountedReturns
from training.imitation.imitation_result import ImitationResult
from training.imitation.imitation_stage import ImitationStage

SMALL = NetworkSpec(hidden=8, layers=1)


def test_a_decisions_return_is_its_reward_and_the_discounted_ones_after_it():
    assert discountedReturns([0.1, 0.0, 1.0], 0.5) == pytest.approx([0.1 + 0.5 * 0.5, 0.5, 1.0])
    assert discountedReturns([], 0.9) == []


def test_the_recording_holds_the_teachers_legal_moves_and_is_the_same_for_a_seed():
    demos = Demonstrations.record(Side.police, "heuristic", ("shortest_path",), 60, keep=0.5, seed=1, gamma=0.997)
    assert len(demos) == 60
    masks = demos.leaves[("action_mask",)]
    assert all(masks[i, a] == 1 for i, a in enumerate(demos.actions))  # every recorded move was legal
    assert any(leaf[:2] == ("observation", "privileged") for leaf in demos.leaves)  # the critic's hidden truth
    assert all(array.dtype == np.float16 for array in demos.leaves.values())
    again = Demonstrations.record(Side.police, "heuristic", ("shortest_path",), 60, keep=0.5, seed=1, gamma=0.997)
    assert np.array_equal(demos.actions, again.actions) and np.array_equal(demos.returns, again.returns)


def test_a_winning_teachers_moves_carry_the_win_in_their_returns():
    # the shortest-path Jack gets home against random police: every move's return holds the discounted +1
    demos = Demonstrations.record(Side.jack, "shortest_path", ("random",), 8, keep=1.0, seed=3, gamma=0.99)
    assert all(r > 0.5 for r in demos.returns)


def test_split_and_batches_cover_every_decision_once():
    demos = Demonstrations.record(Side.jack, "evasive", ("random",), 40, keep=1.0, seed=2, gamma=0.99)
    training, holdout = demos.split(0.25, seed=0)
    assert (len(training), len(holdout)) == (30, 10)
    seen = [len(actions) for _, actions, _ in training.batches(8, np.random.default_rng(0))]
    assert seen == [8, 8, 8, 6]
    observations, actions, returns = next(holdout.batches(4))
    assert observations["observation"]["spots"].dtype == np.float32 and observations["action_mask"].shape[0] == 4


def test_imitation_trains_a_new_network_towards_the_teachers_moves(tmp_path):
    stage = ImitationStage("imitate-shortest", "shortest_path", ("heuristic",), decisions=600, epochs=4, evalGames=2)
    out = tmp_path / "jack" / "imitate-shortest.pt"
    network = NetworkSpec(hidden=32, layers=2)  # the fast run's: smaller ones can't find the way home
    result = imitate.run(stage, Side.jack, network, seed=5, out=out)
    trained = Checkpoint.load(out)
    assert trained.side == Side.jack and trained.network == network and trained.meta["stage"] == "imitate-shortest"
    fresh = Demonstrations.record(Side.jack, "shortest_path", ("heuristic",), 200, keep=1.0, seed=777, gamma=0.99)
    untrained = Checkpoint.new(Side.jack, network, {}).player()
    assert imitate.agreement(trained.player(), fresh) > imitate.agreement(untrained, fresh) + 0.2
    assert 0.0 <= result.rate <= 1.0 and 0.0 <= result.teacherRate <= 1.0 and result.agreement > 0.3


def test_an_imitation_passes_at_its_share_of_the_teachers_rate():
    assert ImitationResult(rate=0.4, teacherRate=0.5, agreement=0.7, passShare=0.8).passed
    assert not ImitationResult(rate=0.39, teacherRate=0.5, agreement=0.9, passShare=0.8).passed


class FakeImitator:
    """Stands in for imitate.run: saves a new network at `out` and reports `rate`."""

    def __init__(self, rate: float = 0.5, teacherRate: float = 0.5):
        self.rate, self.teacherRate = rate, teacherRate
        self.calls: list[tuple[str, Side, int]] = []

    def __call__(self, stage: ImitationStage, side: Side, network: NetworkSpec, seed: int, out: Path):
        self.calls.append((stage.name, side, seed))
        Checkpoint.new(side, network, {"stage": stage.name}).save(out)
        return ImitationResult(self.rate, self.teacherRate, 0.75, stage.passShare)


STAGE = ImitationStage("imitate-evasive", "evasive", ("heuristic", "random"), decisions=10)


def imitationCurriculum(tmp_path, imitator, stages=(STAGE,), plan="imitation") -> Curriculum:
    return Curriculum(
        "warm",
        Side.jack,
        stages,
        network=SMALL,
        trainer=StageTrainer(tmp_path / "runs", {}),
        root=tmp_path / "curricula",
        plan=plan,
        imitator=imitator,
    )


def test_an_imitation_warm_up_hands_its_network_to_the_league(tmp_path):
    imitator = FakeImitator(rate=0.3, teacherRate=0.45)
    c = imitationCurriculum(tmp_path, imitator)
    result = c.run()
    assert imitator.calls == [("imitate-evasive", Side.jack, 1)]
    assert Checkpoint.load(result).meta["stage"] == "imitate-evasive"
    line = "imitate-evasive: not passed, 30% against heuristic, random (evasive 45%, pass at 80% of it), its moves 75%"
    assert c.summaryPath().read_text().startswith(line) and (c.dir / "plan.txt").read_text() == "imitation\n"
    imitationCurriculum(tmp_path, imitator).run()  # a rerun skips the finished stage
    assert len(imitator.calls) == 1


def test_a_warm_up_keeps_to_its_plan_and_imitates_first(tmp_path):
    imitationCurriculum(tmp_path, FakeImitator()).run()
    with pytest.raises(ValueError, match="follows the imitation plan, not reinforcement"):
        imitationCurriculum(tmp_path, FakeImitator(), plan="reinforcement").run()
    later = imitationCurriculum(
        tmp_path / "other", FakeImitator(), stages=(*PLANS["reinforcement"][Side.jack][:1], STAGE)
    )
    with pytest.raises(ValueError, match="imitation trains a new network, so it comes first"):
        later.run()


def test_the_warm_up_progress_follows_the_folders_plan(tmp_path):
    imitationCurriculum(tmp_path, FakeImitator(rate=0.5, teacherRate=0.5)).run()
    lines = warmupProgress(tmp_path / "curricula")
    assert lines[0] == "warm-up warm (imitation):"
    assert lines[1] == "  jack: 1 of 1 stages done" and lines[2].startswith("    imitate-evasive: PASSED")
    assert lines[3] == f"  police: 0 of 1 stages done, next: {IMITATION[Side.police][0].name}"


def test_the_command_line_picks_the_plan(monkeypatch):
    runs = []
    monkeypatch.setattr(cli, "Curriculum", lambda *a, **k: type("Run", (), {"run": lambda self: runs.append((a, k))})())
    cli.main(["--name", "imitate1", "--plan", "imitation"])
    (jackArgs, jackKw), (policeArgs, _) = runs
    assert jackArgs[2] == IMITATION[Side.jack] and policeArgs[2] == IMITATION[Side.police]
    assert jackKw["plan"] == "imitation"


def test_each_side_imitates_its_sensible_bot():
    for side, teacher in ((Side.jack, "evasive"), (Side.police, "heuristic")):
        (stage,) = IMITATION[side]
        assert isinstance(stage, ImitationStage) and stage.teacher == teacher
