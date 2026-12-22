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
from whitechapel.train.envs import EnvFactory, vectorEnv
from whitechapel.train.ppo import ppo
from whitechapel.train.train_request import TrainRequest

log = logging.getLogger(__name__)

TEST_SEED_OFFSET = 10_000  # the evaluation envs' seeds, apart from training's


@dataclass(frozen=True)
class Learner:
    """A training run's learner: its actor and critic, PPO over them, and the
    collectors of its training envs and its evaluation envs (none for a run
    without evaluations: `evalEpisodes` 0)."""

    actor: nn.Module
    critic: nn.Module
    algorithm: PPO
    collector: Collector
    testCollector: Collector | None
    testEnvs: SubprocVectorEnv | None

    @classmethod
    def build(
        cls,
        resources: ExitStack,
        makeEnv: EnvFactory,
        request: TrainRequest,
        network: NetworkSpec,
        init: Checkpoint | None,
    ) -> "Learner":
        """The learner of `network`'s shape (from `init`'s weights, if any), on the
        training device; its envs and the probe that sized it close with `resources`."""
        game, config = request.game, request.config
        side = config.population.seats[0]  # its seats share their spaces, graph and discount
        probe = makeEnv()
        resources.callback(probe.close)
        actor, critic = network.build(probe.observation_space, int(probe.action_space.n), game.graph(side))
        if init is not None:
            actor.load_state_dict(init.actor)
            critic.load_state_dict(init.critic)
            log.info(f"starting from {config.init} ({init.meta.get('run', '?')})")
        device = trainingDevice()
        actor, critic = actor.to(device), critic.to(device)
        log.info(f"the learner trains on {device}")
        gamma = (config.rewards or game.defaultRewards()).gamma(side)
        algorithm = ppo(actor, critic, probe, config.ppo, gamma)
        envs = vectorEnv(makeEnv, config.envs)
        resources.callback(envs.close)
        envs.seed(config.seed)
        collector = Collector(algorithm, envs, VectorReplayBuffer(config.ppo.buffer, config.envs))
        if not config.evalEpisodes:
            return cls(actor, critic, algorithm, collector, None, None)
        testEnvs = vectorEnv(makeEnv, config.envs)
        resources.callback(testEnvs.close)
        testEnvs.seed(config.seed + TEST_SEED_OFFSET)
        return cls(actor, critic, algorithm, collector, Collector(algorithm, testEnvs), testEnvs)
