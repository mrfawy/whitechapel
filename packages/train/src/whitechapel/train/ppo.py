"""The learner: masked PPO (Tianshou 2.0) over the actor and critic, as the
run's PPOConfig says; for an actor with auxiliary heads, PPO followed by their
step (ppo_with_auxiliary.py), as its AuxiliaryConfig says."""

from typing import Any, cast

import gymnasium
from tianshou.algorithm.modelfree.ppo import PPO
from tianshou.algorithm.modelfree.reinforce import ProbabilisticActorPolicy
from tianshou.algorithm.optim import AdamOptimizerFactory
from tianshou.utils.net.common import ActionReprNet
from torch import nn
from torch.distributions import Categorical

from whitechapel.agents.networks import AuxiliaryLearner
from whitechapel.train.auxiliary_step import AuxiliaryStep
from whitechapel.train.ppo_with_auxiliary import PPOWithAuxiliary
from whitechapel.train.train_config import TrainConfig


def ppo(actor: nn.Module, critic: nn.Module, env: gymnasium.Env, config: TrainConfig, gamma: float) -> PPO:
    """The actor's logits (illegal actions masked inside it) as a categorical
    policy, trained by PPO with the critic, for `env`'s spaces; when the actor
    has auxiliary heads, each PPO update is followed by their step."""
    policy = ProbabilisticActorPolicy(
        # Tianshou types its actors as its own classes; ours (agents/networks) are plain
        # torch modules with the same call (obs -> (logits, state)), so typed as its base
        actor=cast(ActionReprNet, actor),
        dist_fn=lambda logits: Categorical(logits=logits),
        action_space=env.action_space,
        observation_space=env.observation_space,
        action_scaling=False,
        action_bound_method=None,
    )
    settings = config.ppo
    arguments: dict[str, Any] = {
        "policy": policy,
        "critic": critic,
        "optim": AdamOptimizerFactory(lr=settings.learningRate),
        "gamma": gamma,
        "gae_lambda": settings.gaeLambda,
        "eps_clip": settings.clip,
        "ent_coef": settings.entropy,
        "vf_coef": settings.valueWeight,
        "max_grad_norm": settings.maxGradNorm,
    }
    if isinstance(actor, AuxiliaryLearner):
        return PPOWithAuxiliary(step=AuxiliaryStep(actor, config.auxiliary, settings.maxGradNorm), **arguments)
    return PPO(**arguments)
