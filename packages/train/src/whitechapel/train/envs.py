"""A training run's environments: the learner's side against its frozen
opponents, in worker processes, and a random learner's rate as the baseline."""

import functools
import random
from collections.abc import Callable

import numpy as np
import torch
from tianshou.env import SubprocVectorEnv

from whitechapel.core.game import Game
from whitechapel.core.observation_keys import ACTION_MASK
from whitechapel.core.side import Side
from whitechapel.train.env_settings import EnvSettings
from whitechapel.train.policy_mix import PolicyMix
from whitechapel.train.single_agent_env import SingleAgentEnv
from whitechapel.train.traced_single_agent_env import TracedSingleAgentEnv

EnvFactory = Callable[[], SingleAgentEnv]
BASELINE_SEED = 10_000  # the random learner's games, apart from training's


def envFactory(game: Game, side: Side, opponent: PolicyMix, settings: EnvSettings) -> EnvFactory:
    """A picklable env constructor (SubprocVectorEnv sends it to the workers)."""
    return functools.partial(SingleAgentEnv, game, side, opponent, settings)


def tracedEnvFactory(
    game: Game, side: Side, opponent: PolicyMix, settings: EnvSettings, opponentSpecs: tuple[str, ...]
) -> EnvFactory:
    """`envFactory`'s env with its games traced (TracedSingleAgentEnv), the
    opponent's players named by `opponentSpecs`, in the mix's order."""
    return functools.partial(TracedSingleAgentEnv, game, side, opponent, settings, opponentSpecs)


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


def randomRate(makeEnv: EnvFactory, side: Side, metric: str, episodes: int, seed: int = BASELINE_SEED) -> float:
    """The metric for a random learner against the same opponents: the baseline."""
    env = makeEnv()
    rng = random.Random(seed)
    for episode in range(episodes):
        obs, _ = env.reset(seed=seed + episode)
        done = False
        while not done:
            obs, _, done, _, _ = env.step(rng.choice(np.flatnonzero(obs[ACTION_MASK])))
    env.close()
    return env.tally.rate(metric, side)
