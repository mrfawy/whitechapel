"""A training run's environments: the learner's side against the frozen
opponent, in worker processes, and a random learner's rate as the baseline."""

import functools
import random
from collections.abc import Callable

import numpy as np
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
    parent once the parent has used PyTorch itself."""
    return SubprocVectorEnv([makeEnv for _ in range(n)], context="spawn")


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
