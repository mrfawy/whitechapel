"""R6 stage 0: can a plain network learn at all? (doc/rl-review.md R6.1)

Jack (plain MLP, masked PPO) against scripted police (rl/bots.py, `--police`,
default random), one night per episode.
Passes when Jack's win rate rises clearly above a random Jack's (default +20
points) within the budget. If it doesn't, fix the pipeline before anything else.

    cd server && uv run python -m training.stage0 --decisions 300000
    make stage0                                       # same, plus TensorBoard

Progress goes to TensorBoard (training/logs/tb/stage0-<time>): Tianshou's own
train/test/update curves plus eval/jack_win_rate. The console gets one line per
epoch.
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

from rl.bots import BOTS, bot
from rl.common import Side
from rl.networks import Critic, MaskedActor
from rl.rewards import RewardConfig
from rl.single_agent import SingleAgentEnv

CHECKPOINTS = Path(__file__).parent / "checkpoints"
TB_LOGS = Path(__file__).parent / "logs" / "tb"


def envFactory(police: str, fixedSeed: Optional[int] = None):
    """A picklable env constructor (SubprocVectorEnv sends it to the workers)."""
    return functools.partial(
        SingleAgentEnv,
        Side.jack,
        opponent=bot(Side.police, police),
        fixedSeed=fixedSeed,
        single_night=True,
    )


def batch(obs):
    if isinstance(obs, dict):
        return {k: batch(v) for k, v in obs.items()}
    return np.asarray(obs)[None]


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
    args = p.parse_args()
    makeEnv = envFactory(args.police, args.fixed_seed)

    torch.manual_seed(args.seed)
    baseline = winRate(makeEnv, None, args.eval_episodes, seed=10_000)
    print(f"random Jack wins {baseline:.1%} of single nights against {args.police} police")

    probe = makeEnv()
    actor = MaskedActor(probe.observation_space, probe.action_space.n)
    critic = Critic(probe.observation_space)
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
        gamma=RewardConfig().gamma_jack,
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

    name = "stage0" if args.fixed_seed is None else f"stage0-fixed{args.fixed_seed}"
    runDir = TB_LOGS / f"{name}-{datetime.now():%Y%m%d-%H%M%S}"
    writer = SummaryWriter(str(runDir))
    writer.add_text("args", str(vars(args)))
    writer.add_scalar("eval/random_jack_win_rate", baseline, 0)
    logger = TensorboardLogger(writer, update_interval=1)  # counted in updates, not steps
    print(f"logging to {runDir} (view: make tensorboard)", flush=True)

    start, envStep = time.time(), 0

    def onTest(epoch, step):
        nonlocal envStep
        envStep = step or 0

    def jackWinRate(stats) -> float:
        # Jack's episode return is +-1 for the outcome plus shaping that stays well
        # inside (-1, 1), so a positive return means Jack won.
        rate = float(np.mean(stats.returns > 0)) if len(stats.returns) else 0.0
        writer.add_scalar("eval/jack_win_rate", rate, envStep)
        print(f"{envStep:>8} decisions  {time.time() - start:6.0f}s  "
              f"Jack win rate {rate:.1%} (random {baseline:.1%})", flush=True)
        return rate

    result = algorithm.run_training(
        OnPolicyTrainerParams(
            training_collector=collector,
            test_collector=testCollector,
            test_step_num_episodes=args.eval_episodes,
            test_fn=onTest,
            compute_score_fn=jackWinRate,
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

    CHECKPOINTS.mkdir(exist_ok=True)
    torch.save({"actor": actor.state_dict(), "critic": critic.state_dict()}, CHECKPOINTS / "stage0_jack.pt")
    envs.close()
    testEnvs.close()
    writer.close()


if __name__ == "__main__":
    main()
