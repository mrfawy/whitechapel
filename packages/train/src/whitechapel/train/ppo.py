"""The learner: masked PPO (Tianshou 2.0) over the actor and critic, as the
PPOConfig says."""

from typing import cast

from gymnasium import spaces
from tianshou.algorithm.modelfree.ppo import PPO
from tianshou.algorithm.modelfree.reinforce import ProbabilisticActorPolicy
from tianshou.algorithm.optim import AdamOptimizerFactory
from tianshou.utils.net.common import ActionReprNet
from torch import nn
from torch.distributions import Categorical

from whitechapel.train.ppo_config import PPOConfig


def ppo(
    actor: nn.Module,
    critic: nn.Module,
    observationSpace: spaces.Space,
    actionSpace: spaces.Space,
    config: PPOConfig,
    gamma: float,
) -> PPO:
    """The actor's logits (illegal actions masked inside it) as a categorical
    policy, trained by PPO with the critic."""
    policy = ProbabilisticActorPolicy(
        # Tianshou types its actors as its own classes; ours (agents/networks) are plain
        # torch modules with the same call (obs -> (logits, state)), so typed as its base
        actor=cast(ActionReprNet, actor),
        dist_fn=lambda logits: Categorical(logits=logits),
        action_space=actionSpace,
        observation_space=observationSpace,
        action_scaling=False,
        action_bound_method=None,
    )
    return PPO(
        policy=policy,
        critic=critic,
        optim=AdamOptimizerFactory(lr=config.learningRate),
        gamma=gamma,
        gae_lambda=config.gaeLambda,
        eps_clip=config.clip,
        ent_coef=config.entropy,
        vf_coef=config.valueWeight,
        max_grad_norm=config.maxGradNorm,
    )
