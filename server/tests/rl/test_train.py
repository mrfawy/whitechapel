"""The training runner's pieces (training/train.py)."""

import pytest

pytest.importorskip("tianshou")  # needs the train group

from rl.networks import NetworkKind, NetworkSpec
from rl.policies import make
from rl.reward_config import RewardConfig
from rl.side import Side
from training.metric import Metric
from training.train import envFactory, parseArgs, randomRate, runName


def test_rate_is_the_learners_win_rate_or_the_arrest_rate():
    assert Metric.win.rate(Side.jack, finished=10, jackWins=3, arrests=5) == 0.3
    assert Metric.win.rate(Side.police, finished=10, jackWins=3, arrests=5) == 0.7
    assert Metric.arrest.rate(Side.police, finished=10, jackWins=3, arrests=5) == 0.5
    assert Metric.win.rate(Side.jack, finished=0, jackWins=0, arrests=0) == 0.0
    assert (Metric.win.rateKey, Metric.arrest.rateKey) == ("win_rate", "arrest_rate")  # checkpoint meta keys


def test_random_baseline_counts_real_outcomes():
    noPoliceShaping = RewardConfig(police_location=0.0, police_hideout=0.0)
    makeEnv = envFactory(Side.jack, make(Side.police, "random"), True, None, noPoliceShaping, belief=False)
    r = randomRate(makeEnv, Side.jack, Metric.win, episodes=5)
    assert 0.0 <= r <= 1.0
    # the police learn with belief on; the arrests counter sees every arrest
    makeEnv = envFactory(Side.police, make(Side.jack, "shortest_path"), True, None, RewardConfig(), belief=True)
    arrestRate = randomRate(makeEnv, Side.police, Metric.arrest, episodes=5)
    assert 0.0 <= arrestRate <= 1.0


def test_run_names_say_what_is_trained():
    args = parseArgs(
        [
            "--side",
            "police",
            "--opponent",
            "training/checkpoints/jack-run/best.pt",
            "--episode",
            "game",
            "--net",
            "gnn",
            "--layers",
            "2",
        ]
    )
    name = runName(args, Side.police, NetworkSpec(NetworkKind.gnn, layers=2))
    assert name.startswith("police-vs-jack-run-gnn2-game-")
    fixed = runName(parseArgs(["--fixed-seed", "3"]), Side.jack, NetworkSpec(NetworkKind.mlp))
    assert fixed.startswith("jack-vs-random-mlp-night-fixed3-")


def test_init_takes_the_checkpoints_shape_and_side(tmp_path):
    from rl.checkpoint import Checkpoint
    from training.train import initFrom

    path = tmp_path / "jack.pt"
    Checkpoint.new(Side.jack, NetworkSpec(NetworkKind.gnn, hidden=16, layers=1), {"run": "j0"}).save(path)

    args = parseArgs(["--init", str(path), "--layers", "3", "--hidden", "64"])
    ck = initFrom(args, Side.jack)
    assert ck is not None and ck.network == NetworkSpec(NetworkKind.gnn, 16, 1) and ck.meta["run"] == "j0"
    assert "-init-" in runName(args, Side.jack, ck.network)
    with pytest.raises(ValueError, match="jack checkpoint"):
        initFrom(parseArgs(["--side", "police", "--init", str(path)]), Side.police)


@pytest.mark.slow
def test_workers_with_a_network_opponent_do_not_hang(tmp_path):
    # Forked workers copy the parent's PyTorch locks; once the parent has used
    # PyTorch, a worker running a network opponent could wait on one forever.
    # vectorEnv starts its workers with spawn. The scenario runs as its own
    # process (scripts/workers_with_a_network_opponent.py), so a hang fails this
    # test with a timeout instead of freezing the suite.
    import os
    import subprocess
    import sys
    from pathlib import Path

    server = Path(__file__).resolve().parents[2]
    script = Path(__file__).parent / "scripts" / "workers_with_a_network_opponent.py"
    env = {**os.environ, "PYTHONPATH": str(server)}
    result = subprocess.run(
        [sys.executable, str(script), str(tmp_path / "police.pt")],
        cwd=server,
        env=env,
        capture_output=True,
        text=True,
        timeout=180,
    )
    assert result.returncode == 0 and "finished" in result.stdout, result.stderr[-2000:]


@pytest.mark.slow
def test_a_short_run_trains_evaluates_and_saves_both_networks(tmp_path, monkeypatch):
    # the whole run() wiring: PPO, the worker envs, evaluation, TensorBoard, checkpoints
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

    from training import paths, train

    monkeypatch.setattr(paths, "CHECKPOINTS", tmp_path / "checkpoints")
    monkeypatch.setattr(paths, "TB_LOGS", tmp_path / "tb")
    args = parseArgs(
        ["--side", "jack", "--opponent", "random", "--episode", "night", "--fixed-seed", "3", "--full-budget"]
        + ["--decisions", "2048", "--epoch", "2048", "--envs", "1", "--eval-episodes", "2"]
        + ["--net", "mlp", "--hidden", "8"]
    )
    result = train.run(args, make(Side.police, "random"))
    assert result.best.parent == result.last.parent == tmp_path / "checkpoints" / result.run
    for path in (result.best, result.last):
        assert make(Side.jack, str(path)).side == Side.jack  # both load and play Jack
    assert 0.0 <= result.lastRate <= 1.0 and result.randomRate == 0.0  # a random Jack never escapes
    events = EventAccumulator(str(tmp_path / "tb" / result.run))
    events.Reload()
    assert [e.step for e in events.Scalars("eval/win_rate")][0] == 0  # evaluated before any learning, then after
    assert len(events.Scalars("eval/win_rate")) >= 2
