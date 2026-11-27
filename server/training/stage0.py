"""R6 stage 0: can a plain network learn at all? (doc/rl-review.md R6.1)

Jack (plain MLP, masked PPO) against scripted police (rl/bots.py, `--police`,
default random), one night per episode.
Passes when Jack's win rate rises clearly above a random Jack's (default +20
points) within the budget. If it doesn't, fix the pipeline before anything else.

    cd server && uv run python -m training.stage0 --decisions 300000
    make stage0                                       # same, plus TensorBoard

Each run has a name (stage0-<net>[-fixedN]-<time>, e.g. stage0-gnn0-...) used for both its outputs:
  training/logs/tb/<run>/        TensorBoard: Tianshou's train/test/update curves
                                 plus eval/jack_win_rate
  training/checkpoints/<run>/    best.pt (highest evaluation win rate), last.pt
The console gets one line per epoch. Watch a checkpoint play: make watch.
"""

import argparse
import functools
import random
import time
from datetime import datetime
from pathlib import Path
from typing import Optional

import numpy as np
import torch
from torch.distributions import Categorical
from tianshou.algorithm import PPO
from tianshou.algorithm.modelfree.reinforce import ProbabilisticActorPolicy
from tianshou.algorithm.optim import AdamOptimizerFactory
from tianshou.data import Collector, VectorReplayBuffer
from tianshou.env import SubprocVectorEnv
from tianshou.trainer import OnPolicyTrainerParams
from tianshou.utils import TensorboardLogger
from torch.utils.tensorboard import SummaryWriter

from rl import policies
from rl.bots import BELIEF_FREE_POLICE, BOTS, bot
from rl.common import Side
from rl.networks import NETS, build
from rl.policies import batch
from rl.rewards import RewardConfig
from rl.single_agent import SingleAgentEnv

CHECKPOINTS = Path(__file__).parent / "checkpoints"
TB_LOGS = Path(__file__).parent / "logs" / "tb"


def envFactory(police: str, fixedSeed: Optional[int] = None, rewards: Optional[RewardConfig] = None):
    """A picklable env constructor (SubprocVectorEnv sends it to the workers).

    Jack is learning, so nobody needs the police belief unless the police bot reads
    it: belief tracking is off against belief-free bots (~12x faster).
    """
    return functools.partial(
        SingleAgentEnv,
        Side.jack,
        opponent=bot(Side.police, police),
        fixedSeed=fixedSeed,
        single_night=True,
        rewards=rewards,
        police_belief=police not in BELIEF_FREE_POLICE,
    )


def winRate(makeEnv, actor, episodes: int, seed: int) -> float:
    """Jack's win rate over fresh episodes; actor=None plays a random Jack."""
    env = makeEnv()
    rng = random.Random(seed)
    wins = 0
    for ep in range(episodes):
        obs, _ = env.reset(seed=seed + ep)
        done = False
        while not done:
            if actor is None:
                a = rng.choice(np.flatnonzero(obs["action_mask"]))
            else:
                with torch.no_grad():
                    logits, _ = actor(batch(obs))
                a = Categorical(logits=logits).sample().item()
            obs, _, done, _, info = env.step(a)
        wins += info["jack_won"] == 1.0
    return wins / episodes


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--decisions", type=int, default=300_000, help="budget in Jack decisions")
    p.add_argument("--epoch", type=int, default=20_000, help="decisions between evaluations")
    p.add_argument("--envs", type=int, default=7)
    p.add_argument("--eval-episodes", type=int, default=200)
    p.add_argument("--target", type=float, default=0.20, help="required gain over a random Jack")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--police", default="random", choices=sorted(BOTS[Side.police]),
                   help="scripted police from rl/bots.py")
    p.add_argument("--fixed-seed", type=int, default=None,
                   help="pipeline check: replay this one game every episode")
    p.add_argument("--jack-distance", type=float, default=RewardConfig().jack_distance,
                   help="weight of Jack's distance-to-hideout shaping (R5)")
    p.add_argument("--net", choices=NETS, default="gnn", help="mlp (flat, B6) or gnn (R3)")
    p.add_argument("--hidden", type=int, default=None, help="width (default: mlp 256, gnn 64)")
    p.add_argument("--layers", type=int, default=0, help="gnn message-passing layers (0: per-node head)")
    args = p.parse_args()
    rewards = RewardConfig(jack_distance=args.jack_distance)
    if args.police in BELIEF_FREE_POLICE:  # no belief to shape police rewards with
        rewards = RewardConfig(jack_distance=args.jack_distance, police_location=0.0, police_hideout=0.0)
    makeEnv = envFactory(args.police, args.fixed_seed, rewards)

    torch.manual_seed(args.seed)
    baseline = winRate(makeEnv, None, args.eval_episodes, seed=10_000)
    print(f"random Jack wins {baseline:.1%} of single nights against {args.police} police")

    probe = makeEnv()
    hidden = args.hidden or (256 if args.net == "mlp" else 64)
    actor, critic = build(args.net, Side.jack, probe.observation_space, probe.action_space.n,
                          hidden, args.layers)
    policy = ProbabilisticActorPolicy(
        actor=actor,
        dist_fn=lambda logits: Categorical(logits=logits),
        action_space=probe.action_space,
        observation_space=probe.observation_space,
        action_scaling=False,
        action_bound_method=None,
    )
    algorithm = PPO(
        policy=policy,
        critic=critic,
        optim=AdamOptimizerFactory(lr=3e-4),
        gamma=rewards.gamma_jack,
        gae_lambda=0.95,
        eps_clip=0.2,
        ent_coef=0.01,
        vf_coef=0.5,
        max_grad_norm=0.5,
    )
    envs = SubprocVectorEnv([makeEnv for _ in range(args.envs)])
    envs.seed(args.seed)
    testEnvs = SubprocVectorEnv([makeEnv for _ in range(args.envs)])
    testEnvs.seed(args.seed + 10_000)
    collector = Collector(algorithm, envs, VectorReplayBuffer(4096, args.envs))
    testCollector = Collector(algorithm, testEnvs)

    name = f"stage0-{args.net}" + (str(args.layers) if args.net == "gnn" else "")
    if args.fixed_seed is not None:
        name += f"-fixed{args.fixed_seed}"
    run = f"{name}-{datetime.now():%Y%m%d-%H%M%S}"
    checkpoints = CHECKPOINTS / run
    writer = SummaryWriter(str(TB_LOGS / run))
    writer.add_text("args", str(vars(args)))
    writer.add_scalar("eval/random_jack_win_rate", baseline, 0)
    logger = TensorboardLogger(writer, update_interval=1)  # counted in updates, not steps
    print(f"run {run}: TensorBoard (make tensorboard) and {checkpoints}", flush=True)

    start, envStep, lastRate = time.time(), 0, 0.0

    def onTest(epoch, step):
        nonlocal envStep
        envStep = step or 0
        testEnvs.set_env_attr("finishedEpisodes", 0)
        testEnvs.set_env_attr("jackWins", 0)

    def jackWinRate(stats) -> float:
        # from the real outcomes the test envs counted, not from returns (shaping
        # can push a lost game's return above 0)
        nonlocal lastRate
        games = sum(testEnvs.get_env_attr("finishedEpisodes"))
        lastRate = sum(testEnvs.get_env_attr("jackWins")) / games if games else 0.0
        writer.add_scalar("eval/jack_win_rate", lastRate, envStep)
        print(f"{envStep:>8} decisions  {time.time() - start:6.0f}s  "
              f"Jack win rate {lastRate:.1%} (random {baseline:.1%})", flush=True)
        return lastRate

    def saveCheckpoint(fileName: str, rate: float):
        meta = {"run": run, "decisions": envStep, "win_rate": rate, "args": vars(args)}
        policies.save(checkpoints / fileName, Side.jack, actor, critic, args.net, hidden, args.layers, meta)

    result = algorithm.run_training(
        OnPolicyTrainerParams(
            training_collector=collector,
            test_collector=testCollector,
            test_step_num_episodes=args.eval_episodes,
            test_fn=onTest,
            compute_score_fn=jackWinRate,
            save_best_fn=lambda _: saveCheckpoint("best.pt", lastRate),
            stop_fn=lambda rate: rate >= baseline + args.target,
            max_epochs=max(1, args.decisions // args.epoch),
            epoch_num_steps=args.epoch,
            collection_step_num_env_steps=2048,
            update_step_num_repetitions=4,
            batch_size=256,
            test_in_training=False,
            logger=logger,
            verbose=False,
            show_progress=False,
        )
    )
    best = result.best_score
    verdict = "PASS" if best >= baseline + args.target else "FAIL"
    print(f"{verdict}: best win rate {best:.1%} vs random {baseline:.1%} (target +{args.target:.0%})")

    saveCheckpoint("last.pt", lastRate)
    print(f"saved {checkpoints / 'best.pt'} (win rate {best:.1%}) and last.pt")
    envs.close()
    testEnvs.close()
    writer.close()


if __name__ == "__main__":
    main()
