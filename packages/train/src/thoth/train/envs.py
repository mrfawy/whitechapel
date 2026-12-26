"""A training run's environments: the learner's side against its frozen
training opponents, in worker processes."""

import functools
from collections.abc import Callable, Sequence

import torch
from tianshou.env import SubprocVectorEnv

from thoth.agents.networks import NetworkSpec
from thoth.core.game import Game
from thoth.core.seats import seatsOf
from thoth.core.side import Side
from thoth.train.env_settings import EnvSettings
from thoth.train.policy_mix import PolicyMix
from thoth.train.single_agent_env import SingleAgentEnv
from thoth.train.train_config import TrainConfig

EnvFactory = Callable[[], SingleAgentEnv]


def trainingEnvs(game: Game, config: TrainConfig, episode: str, network: NetworkSpec) -> EnvFactory:
    """The run's training env: its learner (of `network`, through its
    representations) against its training opponents, made from their specs, a
    mix drawn from by weight once a game, each game one `episode`; in a
    symmetric game the learner takes either seat, and the mix the other (a mix
    made for each)."""
    side = config.side
    opponents = [PolicyMix.of(game, seat.opponent, config.trainingOpponents) for seat in seatsOf(game, side)]
    settings = EnvSettings(episode, config.fixedSeed, config.rewards, network.representations)
    return envFactory(game, side, opponents, settings)


def envFactory(game: Game, side: Side, opponents: Sequence[PolicyMix], settings: EnvSettings) -> EnvFactory:
    """A picklable env constructor (SubprocVectorEnv sends it to the workers)."""
    return functools.partial(SingleAgentEnv, game, side, opponents, settings)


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
