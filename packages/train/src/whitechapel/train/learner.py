import logging
from contextlib import ExitStack
from dataclasses import dataclass

from tianshou.algorithm.modelfree.ppo import PPO
from tianshou.data import Collector, VectorReplayBuffer
from tianshou.env import SubprocVectorEnv
from torch import nn

from whitechapel.agents.checkpoint import Checkpoint
from whitechapel.agents.networks import NetworkSpec
from whitechapel.train.device import trainingDevice
from whitechapel.train.envs import vectorEnv
from whitechapel.train.ppo import ppo
from whitechapel.train.run_envs import RunEnvs
from whitechapel.train.train_request import TrainRequest

log = logging.getLogger(__name__)

TEST_SEED_OFFSET = 10_000  # the evaluation envs' seeds, apart from training's


@dataclass(frozen=True)
class Learner:
    """A training run's learner: its actor and critic, PPO over them, and the
    collectors of its training and its evaluation envs."""

    actor: nn.Module
    critic: nn.Module
    algorithm: PPO
    collector: Collector
    testCollector: Collector
    testEnvs: SubprocVectorEnv

    @classmethod
    def build(
        cls,
        resources: ExitStack,
        envs: RunEnvs,
        request: TrainRequest,
        network: NetworkSpec,
        start: Checkpoint | None,
    ) -> "Learner":
        """The learner of `network`'s shape (from `start`'s weights, if any), on the
        training device, its collectors on the run's training and evaluation
        envs; those and the probe that sized it close with `resources`."""
        game, config, side = request.game, request.config, request.config.side
        probe = envs.training()
        resources.callback(probe.close)
        actor, critic = network.build(probe.observation_space, int(probe.action_space.n), game.graph(side))
        if start is not None:
            start.loadInto(actor, critic)
            log.info(f"starting from {config.start} ({start.meta.get('run', '?')})")
        device = trainingDevice()
        actor, critic = actor.to(device), critic.to(device)
        log.info(f"the learner trains on {device}")
        gamma = (config.rewards or game.defaultRewards()).gamma(side)
        algorithm = ppo(actor, critic, probe, config, gamma)
        trainingEnvs = vectorEnv(envs.training, config.envs)
        resources.callback(trainingEnvs.close)
        trainingEnvs.seed(config.seed)
        testEnvs = vectorEnv(envs.evaluation, config.envs)
        resources.callback(testEnvs.close)
        testEnvs.seed(config.seed + TEST_SEED_OFFSET)
        collector = Collector(algorithm, trainingEnvs, VectorReplayBuffer(config.ppo.buffer, config.envs))
        return cls(actor, critic, algorithm, collector, Collector(algorithm, testEnvs), testEnvs)
