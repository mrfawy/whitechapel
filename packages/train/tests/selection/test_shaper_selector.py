"""The shaper selector (train/selection/shaper_selector.py): one trial per shaper,
the same run but for its rewards and its label."""

from dataclasses import replace

import pytest

from packages.train.tests.selection.helpers import SHAPERS, FakeTrainer, loaded
from whitechapel.toy.toy_rewards import ToyRewards
from whitechapel.toy.toy_side import ToySide


def test_each_shaper_is_a_candidate_whose_run_differs_only_in_its_rewards_and_label(tmp_path):
    trainer = FakeTrainer()
    selector = loaded(tmp_path, SHAPERS, trainer=trainer)
    selector.run()
    runs = {request.config.rewards.shaper(ToySide.runner): request.config for request in trainer.calls}
    assert {shaper: run.rewards for shaper, run in runs.items()} == {
        "none": ToyRewards(gammaRunner=0.9),
        "home": ToyRewards(runnerShaper="home", gammaRunner=0.9),
    }  # the game's for the side, with the file's reward keys and the shaper
    assert {shaper: run.runLabel for shaper, run in runs.items()} == {
        "none": "runner-shapers-none",
        "home": "runner-shapers-home",
    }
    baseline = runs["none"]
    assert replace(runs["home"], rewards=baseline.rewards, runLabel=baseline.runLabel) == baseline  # the seed too
    assert baseline.side == ToySide.runner and baseline.schedule.budget == 2000
    assert all(request.checkpoints == tmp_path / "runner-shapers" / "runs" for request in trainer.calls)


def test_a_shaper_the_side_has_none_of_or_a_shaper_in_the_shared_run_is_refused_at_load(tmp_path):
    with pytest.raises(ValueError, match="the runner has no shaper 'pursuit'"):
        loaded(tmp_path, SHAPERS, "--values", "none", "pursuit")  # the chaser's
    with pytest.raises(ValueError, match=r"a shaper selection sets \[runner.rewards\] shaper for each candidate"):
        loaded(tmp_path, SHAPERS, "--runner-rewards-shaper", "home")
