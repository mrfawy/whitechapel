#!/usr/bin/env python

# Configure.
from math import gamma
from ray import tune
from ray.rllib.algorithms.ppo import PPOConfig
from ChapelPoliceEnv import ChapelPoliceEnv

# https://github.com/ray-project/ray/blob/master/rllib/examples/models/action_mask_model.py
from ray.rllib.models.tf.fcnet import FullyConnectedNetwork
from ray.rllib.models.tf.tf_modelv2 import TFModelV2
from ray.rllib.models import ModelCatalog
from gym.spaces import Box, Dict

from ray.rllib.utils.framework import try_import_tf

tf1, tf, tfv = try_import_tf()

# also check from scratch at : https://github.com/ray-project/ray/blob/master/rllib/examples/custom_keras_model.py
class ActionMaskModel(TFModelV2):
    """Model that handles simple discrete action masking.
    This assumes the outputs are logits for a single Categorical action dist.
    Getting this to work with a more complex output (e.g., if the action space
    is a tuple of several distributions) is also possible but left as an
    exercise to the reader.
    """

    def __init__(
        self, obs_space, action_space, num_outputs, model_config, name, **kwargs
    ):

        orig_space = getattr(obs_space, "original_space", obs_space)
        assert (
            isinstance(orig_space, Dict)
            and "action_mask" in orig_space.spaces
            and "observations" in orig_space.spaces
        )
        super().__init__(obs_space, action_space, num_outputs, model_config, name)

        print(model_config)
        self.internal_model = FullyConnectedNetwork(
            orig_space["observations"],
            action_space,
            num_outputs,
            model_config,
            name + "_internal",
        )

        # disable action masking --> will likely lead to invalid actions
        self.no_masking = model_config["custom_model_config"].get("no_masking", False)

    def forward(self, input_dict, state, seq_lens):
        # Extract the available actions tensor from the observation.
        action_mask = input_dict["obs"]["action_mask"]

        # Compute the unmasked logits.
        logits, _ = self.internal_model({"obs": input_dict["obs"]["observations"]})

        # If action masking is disabled, directly return unmasked logits
        if self.no_masking:
            return logits, state

        # Convert action_mask into a [0.0 || -inf]-type mask.
        inf_mask = tf.maximum(tf.math.log(action_mask), tf.float32.min)
        masked_logits = logits + inf_mask

        # Return masked logits.
        return masked_logits, state

    def value_function(self):
        return self.internal_model.value_function()


ModelCatalog.register_custom_model("my_tf_model", ActionMaskModel)
config = (
    PPOConfig()
    .environment(env=ChapelPoliceEnv)
    .training(
        model={"custom_model": "my_tf_model","fcnet_hiddens":[64,64],"vf_share_layers":True},
        # lr=tune.grid_search([0.0003]),
        lr=0.0003),
        gamma=0.99,
    )
    .rollouts(
        batch_mode="complete_episodes",num_rollout_workers=6, num_envs_per_worker=8,horizon=200
    )
    .multi_agent()
)

# tuner=tune.Tuner("PPO",config=config.to_dict())
# results = tuner.fit()

# ref: https://github.com/ray-project/ray/blob/master/python/ray/tune/tune.py
results = tune.run(
    "PPO",
    name="singlepolice",
    config=config.to_dict(),
    mode="max",
    metric="episode_reward_mean",
    checkpoint_freq=5,  #  How many training iterations between checkpoints.
    keep_checkpoints_num=10,  # needs checkpoint_score_attr
    checkpoint_score_attr="episode_reward_mean",
    resume="AUTO",
    local_dir="~/ray_results",
)


# algo = config.build()
# episodes = 1
# for i in range(episodes):
#     print(algo.train())

from ray.train.rl.rl_predictor import RLPredictor

predictor = RLPredictor.from_checkpoint(checkpoint)
