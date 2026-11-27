"""R6 stage 0: can a plain network learn at all? (doc/rl-review.md R6.1)

Jack (plain MLP, masked PPO) against random police, one night per episode.
Passes when Jack's win rate rises clearly above a random Jack's (default +20
points) within the budget. If it doesn't, fix the pipeline before anything else.

    cd server && uv run python -m training.stage0 --decisions 300000
"""

import argparse
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch.distributions import Categorical
from tianshou.algorithm import PPO
from tianshou.algorithm.modelfree.reinforce import ProbabilisticActorPolicy
from tianshou.algorithm.optim import AdamOptimizerFactory
from tianshou.data import Collector, VectorReplayBuffer
from tianshou.env import SubprocVectorEnv
from tianshou.trainer import OnPolicyTrainerParams

from rl.networks import Critic, MaskedActor
from rl.rewards import RewardConfig
from rl.single_agent import SingleAgentEnv

CHECKPOINTS = Path(__file__).parent / "checkpoints"


def makeEnv():
    return SingleAgentEnv("jack", single_night=True)


def batch(obs):
    if isinstance(obs, dict):
        return {k: batch(v) for k, v in obs.items()}
    return np.asarray(obs)[None]


def winRate(actor, episodes: int, seed: int) -> float:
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
    args = p.parse_args()

    torch.manual_seed(args.seed)
    baseline = winRate(None, args.eval_episodes, seed=10_000)
    print(f"random Jack wins {baseline:.1%} of single nights against random police")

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
    collector = Collector(algorithm, envs, VectorReplayBuffer(4096, args.envs))

    start, decisions = time.time(), 0
    while decisions < args.decisions:
        algorithm.run_training(
            OnPolicyTrainerParams(
                training_collector=collector,
                max_epochs=1,
                epoch_num_steps=args.epoch,
                collection_step_num_env_steps=2048,
                update_step_num_repetitions=4,
                batch_size=256,
                test_in_training=False,
                verbose=False,
                show_progress=False,
            )
        )
        decisions += args.epoch
        rate = winRate(actor, args.eval_episodes, seed=20_000)
        print(
            f"{decisions:>8} decisions  {time.time() - start:6.0f}s  "
            f"Jack win rate {rate:.1%} (random {baseline:.1%})",
            flush=True,
        )
        if rate >= baseline + args.target:
            print(f"PASS: +{rate - baseline:.1%} over a random Jack")
            break
    else:
        print(f"FAIL: no +{args.target:.0%} gain within {args.decisions} decisions")

    CHECKPOINTS.mkdir(exist_ok=True)
    torch.save({"actor": actor.state_dict(), "critic": critic.state_dict()}, CHECKPOINTS / "stage0_jack.pt")
    envs.close()


if __name__ == "__main__":
    main()
