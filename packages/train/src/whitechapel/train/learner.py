import logging
from contextlib import ExitStack
from dataclasses import dataclass

from tianshou.algorithm.modelfree.ppo import PPO
from tianshou.data import Collector, VectorReplayBuffer
from torch import nn

from whitechapel.agents.checkpoint import Checkpoint
from whitechapel.agents.networks import NetworkSpec
from whitechapel.train.device import trainingDevice
from whitechapel.train.envs import EnvFactory, vectorEnv
from whitechapel.train.ppo import ppo
from whitechapel.train.train_request import TrainRequest

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class Learner:
    """A PPO run's learner: its actor and critic, PPO over them, and the
    collector of its training envs."""

    actor: nn.Module
    critic: nn.Module
    algorithm: PPO
    collector: Collector

    @property
    def networks(self) -> tuple[nn.Module, nn.Module]:
        """The actor and the critic, as a checkpoint saves them."""
        return self.actor, self.critic

    @classmethod
    def build(
        cls,
        resources: ExitStack,
        makeEnv: EnvFactory,
        request: TrainRequest,
        network: NetworkSpec,
        start: Checkpoint | None,
    ) -> "Learner":
        """The learner of `network`'s shape (from `start`'s weights, if any), on the
        training device, its collector on the run's training envs (`makeEnv`'s);
        those and the probe that sized it close with `resources`."""
        game, config, side = request.game, request.config, request.config.side
        probe = makeEnv()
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
        trainingEnvs = vectorEnv(makeEnv, config.envs)
        resources.callback(trainingEnvs.close)
        trainingEnvs.seed(config.seed)
        collector = Collector(algorithm, trainingEnvs, VectorReplayBuffer(config.ppo.buffer, config.envs))
        return cls(actor, critic, algorithm, collector)
