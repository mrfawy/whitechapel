#!/usr/bin/env python

# Configure.
from math import gamma
from ray import tune
from ray.rllib.algorithms.ppo import PPOConfig
from ChapelPoliceEnv import ChapelPoliceEnv

# https://github.com/ray-project/ray/blob/master/rllib/examples/models/action_mask_model.py
from ray.rllib.models.tf.fcnet import FullyConnectedNetwork
from ray.rllib.models.tf.tf_modelv2 import TFModelV2
from ray.rllib.models.tf.misc import normc_initializer
from ray.rllib.models import ModelCatalog
from gym.spaces import Box, Dict

from ray.rllib.utils.framework import try_import_tf

tf1, tf, tfv = try_import_tf()

# also check from scratch at : https://github.com/ray-project/ray/blob/master/rllib/examples/custom_keras_model.py
class ActionMaskModel(TFModelV2):
    """Model that handles simple discrete action masking."""
    def __init__(self, obs_space, action_space, num_outputs, model_config, name):
        super(ActionMaskModel, self).__init__(
            obs_space, action_space, num_outputs, model_config, name
        )
        orig_space = getattr(obs_space, "original_space", obs_space)
        assert (
            isinstance(orig_space, Dict)
            and "action_mask" in orig_space.spaces
            and "observations" in orig_space.spaces
        )
        obs=orig_space["observations"]
        # print(f"obs:{obs.shape}")
        self.inputs = tf.keras.layers.Input(shape=obs.shape, name="observations")
        layer_1 = tf.keras.layers.Dense(
            1024,
            name="my_layer1",
            activation=tf.nn.relu,
            kernel_initializer=normc_initializer(1.0),
        )(self.inputs)
        layer_2 = tf.keras.layers.Dense(
            1024,
            name="my_layer2",
            activation=tf.nn.relu,
            kernel_initializer=normc_initializer(1.0),
        )(layer_1)
        layer_out = tf.keras.layers.Dense(
            num_outputs,
            name="my_out",
            activation=None,
            kernel_initializer=normc_initializer(0.01),
        )(layer_2)
        value_out = tf.keras.layers.Dense(
            1,
            name="value_out",
            activation=None,
            kernel_initializer=normc_initializer(0.01),
        )(layer_2)
        self.internal_model= tf.keras.Model(self.inputs, [layer_out, value_out])

    def forward(self, input_dict, state, seq_lens):
        # Extract the available actions tensor from the observation.
        action_mask = input_dict["obs"]["action_mask"]
        obs= input_dict["obs"]["observations"]
        # print(f"obs:{obs}")
        # Compute the unmasked logits.
        logits, self._value_out = self.internal_model({"observations":obs})

        # Convert action_mask into a [0.0 || -inf]-type mask.
        inf_mask = tf.maximum(tf.math.log(action_mask), tf.float32.min)
        masked_logits = logits + inf_mask

        # Return masked logits.
        return masked_logits, state

    def value_function(self):
        return tf.reshape(self._value_out, [-1])



ModelCatalog.register_custom_model("my_tf_model", ActionMaskModel)
config = (
    PPOConfig()
    .environment(env=ChapelPoliceEnv)
    .training(
        model={"custom_model": "my_tf_model"},
        lr=tune.grid_search([.0003]),
        sgd_minibatch_size=64
    )
    .rollouts(batch_mode="complete_episodes", num_rollout_workers=1, num_envs_per_worker=4)
)

# tuner=tune.Tuner("PPO",config=config.to_dict())
# results = tuner.fit()
from  ray.tune.schedulers import ASHAScheduler
asha_scheduler = ASHAScheduler(
    time_attr='training_iteration',
    metric='episode_reward_mean',
    mode='max',
    max_t=100,
    grace_period=10,
    reduction_factor=3,
    brackets=1)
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
    scheduler=asha_scheduler
)


# algo = config.build()
# episodes = 1
# for i in range(episodes):
#     print(algo.train())

from ray.train.rl.rl_predictor import RLPredictor

predictor = RLPredictor.from_checkpoint(checkpoint)
