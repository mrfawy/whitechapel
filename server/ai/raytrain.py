#!/usr/bin/env python

# Configure.
from math import gamma
from ray import tune
from ray.rllib.algorithms.ppo import PPOConfig
from ChapelPoliceEnv import ChapelPoliceEnv

# https://github.com/ray-project/ray/blob/master/rllib/examples/models/action_mask_model.py
from ray.rllib.models.tf.fcnet import FullyConnectedNetwork
from ray.rllib.models.tf.misc import normc_initializer
from ray.rllib.models import ModelCatalog
from gym.spaces import Box, Dict

from ActionMaskModel import ActionMaskModel

ModelCatalog.register_custom_model("my-model", ActionMaskModel)
from RandomPolicy import RandomPolicy


def policy_mapping_fn(agentId, episode, worker, **kwargs):
    if agentId != "jack":
        return "police-policy"
    else:
        return "jack-policy"


env = ChapelPoliceEnv(None)
config = (
    PPOConfig()
    .environment(env=ChapelPoliceEnv)
    .training(
        model={"custom_model": "my-model"},
        # lr=tune.grid_search([.0003]),
        lr=0.0003,
    )
    .rollouts(
        batch_mode="complete_episodes", num_rollout_workers=6, num_envs_per_worker=1
    )
    .multi_agent(
        policies={
            "police-policy": (
                None,
                env.policeMaskedObservationSpace,
                env.policeActionSpace,
                {},
            ),
            "jack-policy": (
                None,
                env.jackMaskedObservationSpace,
                env.jackActionSpace,
                {},
            ),
            # "police-policy": (RandomPolicy,env.policeMaskedObservationSpace,env.policeActionSpace, {}),
        },
        policies_to_train=["police-policy"],
        policy_mapping_fn=policy_mapping_fn,
    )
)


class ChapelCallBacks(DefaultCallbacks):
    def on_episode_created(
        self,
        *,
        worker: "RolloutWorker",
        base_env: BaseEnv,
        policies: Dict[PolicyID, Policy],
        env_index: int,
        episode: Union[Episode, EpisodeV2],
        **kwargs,
    ) -> None:
        pass


# tuner=tune.Tuner("PPO",config=config.to_dict())
# results = tuner.fit()
from ray.tune.schedulers import ASHAScheduler

asha_scheduler = ASHAScheduler(
    time_attr="training_iteration",
    metric="episode_reward_mean",
    mode="max",
    max_t=100,
    grace_period=10,
    reduction_factor=3,
    brackets=1,
)
# ref: https://github.com/ray-project/ray/blob/master/python/ray/tune/tune.py
results = tune.run(
    "PPO",
    name="singlepolice",
    config=config.to_dict(),
    checkpoint_freq=5,  #  How many training iterations between checkpoints.
    keep_checkpoints_num=10,  # needs checkpoint_score_attr
    checkpoint_score_attr="episode_reward_mean",
    resume="AUTO",
    local_dir="~/ray_results",
    # scheduler=asha_scheduler,
    stop={
        # "training_iteration": 1
        "timesteps_total": 1e6
    },
    callbacks=ChapelCallBacks,
)
