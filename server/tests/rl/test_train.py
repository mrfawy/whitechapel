"""The training runner's pieces (training/train.py)."""

import pytest

pytest.importorskip("tianshou")  # needs the train group

from rl.common import Side
from rl.policies import make
from rl.rewards import RewardConfig
from training.train import envFactory, parseArgs, randomRate, rate, runName


def test_rate_is_the_learners_win_rate_or_the_arrest_rate():
    assert rate(Side.jack, "win", finished=10, jackWins=3, arrests=5) == 0.3
    assert rate(Side.police, "win", finished=10, jackWins=3, arrests=5) == 0.7
    assert rate(Side.police, "arrest", finished=10, jackWins=3, arrests=5) == 0.5
    assert rate(Side.jack, "win", finished=0, jackWins=0, arrests=0) == 0.0


def test_random_baseline_counts_real_outcomes():
    noPoliceShaping = RewardConfig(police_location=0.0, police_hideout=0.0)
    makeEnv = envFactory(Side.jack, make(Side.police, "random"), True, None, noPoliceShaping, belief=False)
    r = randomRate(makeEnv, Side.jack, "win", episodes=5)
    assert 0.0 <= r <= 1.0
    # the police learn with belief on; the arrests counter sees every arrest
    makeEnv = envFactory(Side.police, make(Side.jack, "shortest_path"), True, None, RewardConfig(), belief=True)
    arrestRate = randomRate(makeEnv, Side.police, "arrest", episodes=5)
    assert 0.0 <= arrestRate <= 1.0


def test_run_names_say_what_is_trained():
    args = parseArgs(["--side", "police", "--opponent", "training/checkpoints/jack-run/best.pt",
                      "--episode", "game", "--net", "gnn", "--layers", "2"])
    name = runName(args, Side.police, None)
    assert name.startswith("police-vs-jack-run-gnn2-game-")
    assert runName(parseArgs(["--fixed-seed", "3"]), Side.jack, None).startswith("jack-vs-random-gnn2-night-fixed3-")
