"""The training runner's pieces (training/train.py)."""

import pytest

pytest.importorskip("tianshou")  # needs the train group

from rl.side import Side
from rl.policies import make
from rl.reward_config import RewardConfig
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


def test_init_takes_the_checkpoints_shape_and_side(tmp_path):
    from rl import checkpoints
    from rl.env import WhitechapelEnv
    from rl.networks import build
    from training.train import initFrom

    env = WhitechapelEnv()
    space, n = env.observation_space(Side.jack), env.action_space(Side.jack).n
    actor, critic = build("gnn", Side.jack, space, n, hidden=16, layers=1)
    path = tmp_path / "jack.pt"
    checkpoints.save(path, Side.jack, actor, critic, "gnn", 16, 1, {"run": "j0"})

    args = parseArgs(["--init", str(path), "--layers", "3", "--hidden", "64"])
    ck = initFrom(args, Side.jack)
    assert (args.net, args.hidden, args.layers) == ("gnn", 16, 1) and ck["meta"]["run"] == "j0"
    assert "-init-" in runName(args, Side.jack, None)
    with pytest.raises(SystemExit, match="jack checkpoint"):
        initFrom(parseArgs(["--side", "police", "--init", str(path)]), Side.police)


WORKERS_WITH_A_NETWORK_OPPONENT = """
import functools, logging, sys
from pathlib import Path
logging.disable(logging.WARNING)
import numpy as np
from rl import checkpoints
from rl.env import WhitechapelEnv
from rl.networks import batch, build
from rl.policies import make
from rl.side import Side
from rl.single_agent import SingleAgentEnv
from training.train import vectorEnv

env = WhitechapelEnv()
space = env.observation_space(Side.police)
actor, critic = build("gnn", Side.police, space, env.action_space(Side.police).n, 16, 2)
env.reset(seed=1)
for _ in range(3):  # the parent uses PyTorch first, as the league does in its bootstrap
    actor(batch(env.observe(Side.police)))
checkpoints.save(Path(sys.argv[1]), Side.police, actor, critic, "gnn", 16, 2, {})
makeEnv = functools.partial(SingleAgentEnv, Side.jack, opponent=make(Side.police, sys.argv[1]), single_night=True)
envs = vectorEnv(makeEnv, 2)
obs, _ = envs.reset()
for _ in range(10):
    obs, _, done, _, _ = envs.step(np.array([int(np.flatnonzero(o["action_mask"])[0]) for o in obs]))
    if done.any():
        obs, _ = envs.reset()
envs.close()
print("finished")
"""


def test_workers_with_a_network_opponent_do_not_hang(tmp_path):
    # Forked workers copy the parent's PyTorch locks; once the parent has used
    # PyTorch, a worker running a network opponent could wait on one forever.
    # vectorEnv starts its workers with spawn. Run in a subprocess, so a hang
    # fails this test (timeout) instead of freezing the suite.
    import subprocess
    import sys
    from pathlib import Path

    server = Path(__file__).resolve().parents[2]
    result = subprocess.run([sys.executable, "-c", WORKERS_WITH_A_NETWORK_OPPONENT, str(tmp_path / "police.pt")],
                            cwd=server, capture_output=True, text=True, timeout=180)
    assert result.returncode == 0 and "finished" in result.stdout, result.stderr[-2000:]
