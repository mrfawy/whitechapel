"""A training run's environments: the learner's side against the frozen
opponent, in worker processes, and a random learner's rate as the baseline."""

import functools
import random
from collections.abc import Callable

import numpy as np
import torch
from tianshou.env import SubprocVectorEnv

from rl.episode import Episode
from rl.policies import Policy
from rl.reward_config import RewardConfig
from rl.side import Side
from rl.single_agent import SingleAgentEnv
from training.metric import Metric

EnvFactory = Callable[[], SingleAgentEnv]


def envFactory(
    side: Side, opponent: Policy, episode: Episode, fixedSeed: int | None, rewards: RewardConfig, belief: bool
) -> EnvFactory:
    """A picklable env constructor (SubprocVectorEnv sends it to the workers)."""
    return functools.partial(
        SingleAgentEnv,
        side,
        opponent=opponent,
        fixedSeed=fixedSeed,
        singleNight=episode.singleNight,
        rewardConfig=rewards,
        policeBelief=belief,
    )


def vectorEnv(makeEnv: EnvFactory, n: int) -> SubprocVectorEnv:
    """`n` envs in worker processes, started with spawn, not fork: a forked worker
    that runs PyTorch (a network opponent) can deadlock on locks copied from the
    parent once the parent has used PyTorch itself. Each worker runs PyTorch on
    one thread (`inWorker`)."""
    return SubprocVectorEnv([functools.partial(inWorker, makeEnv) for _ in range(n)], context="spawn")


def inWorker(makeEnv: EnvFactory) -> SingleAgentEnv:
    """A worker's env, with PyTorch on one thread: by default every worker's
    opponent network would use a thread per core, and n workers on n cores
    would fight over them (on the 8-core training machine, a load of 22)."""
    torch.set_num_threads(1)
    return makeEnv()


def randomRate(makeEnv: EnvFactory, side: Side, metric: Metric, episodes: int, seed: int = 10_000) -> float:
    """The metric for a random learner against the same opponent: the baseline."""
    env = makeEnv()
    rng = random.Random(seed)
    for episode in range(episodes):
        obs, _ = env.reset(seed=seed + episode)
        done = False
        while not done:
            obs, _, done, _, _ = env.step(rng.choice(np.flatnonzero(obs["action_mask"])))
    env.close()
    return metric.rate(side, env.finishedEpisodes, env.jackWins, env.arrests)
