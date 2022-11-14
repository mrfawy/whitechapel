from gym.spaces import Box, Dict, Discrete
from ray.rllib.utils.framework import try_import_tf
from ray.rllib.models.tf.tf_modelv2 import TFModelV2
from ray.rllib.models.tf.fcnet import FullyConnectedNetwork
from ray.rllib.models.tf.misc import normc_initializer
import numpy as np

tf1, tf, tfv = try_import_tf()

# also check from scratch at : https://github.com/ray-project/ray/blob/master/rllib/examples/custom_keras_model.py
class ActionMaskModel(TFModelV2):
    """Model that handles simple discrete action masking."""

    def __init__(self, obs_space, action_space, num_outputs, model_config, name):
        super(ActionMaskModel, self).__init__(
            obs_space, action_space, num_outputs, model_config, name
        )
        # print(f"ACTIONMODEL INIT: num_outputs:{num_outputs}")
        orig_space = getattr(obs_space, "original_space", obs_space)
        assert (
            isinstance(orig_space, Dict)
            and "action_mask" in orig_space.spaces
            and "observations" in orig_space.spaces
        )
        obs = orig_space["observations"]

        self.inputs = tf.keras.layers.Input(shape=obs.shape, name="observations")
        layer_1 = tf.keras.layers.Dense(
            512,
            name="my_layer1",
            activation=tf.nn.relu,
            kernel_initializer=normc_initializer(1.0),
        )(self.inputs)
        layer_2 = tf.keras.layers.Dense(
            512,
            name="my_layer2",
            activation=tf.nn.relu,
            kernel_initializer=normc_initializer(1.0),
        )(layer_1)
        # layer_3 = tf.keras.layers.Dense(
        #     512,
        #     name="my_layer3",
        #     activation=tf.nn.relu,
        #     kernel_initializer=normc_initializer(1.0),
        # )(layer_2)
        self.lstm = tf.keras.layers.LSTM(512, name="LSTM", activation=tf.nn.relu)
        self.layer_out = tf.keras.layers.Dense(
            num_outputs,
            name="my_out",
            activation=None,
            kernel_initializer=normc_initializer(0.01),
        )
        self.value_out = tf.keras.layers.Dense(
            1,
            name="value_out",
            activation=None,
            kernel_initializer=normc_initializer(0.01),
        )
        # self.internal_model = tf.keras.Model(self.inputs, [layer_out, value_out])
        self.prelstm = tf.keras.Model(self.inputs, layer_2)

    def forward(self, input_dict, state, seq_lens):
        # Extract the available actions tensor from the observation.
        action_mask = input_dict["obs"]["action_mask"]
        obs = input_dict["obs"]["observations"]
        # print(f"obs:{obs}")
        # Compute the unmasked logits.
        input = {"observations": obs}
        x = self.prelstm(input)
        # LSTM expects 3D (n_samples, time_steps, features) so we convert from(batch,features)
        x = tf.expand_dims(x, axis=1)
        x = self.lstm(x)
        logits, self._value_out = self.layer_out(x), self.value_out(x)

        # Convert action_mask into a [0.0 || -inf]-type mask.
        inf_mask = tf.maximum(tf.math.log(action_mask), tf.float32.min)
        masked_logits = logits + inf_mask

        # Return masked logits.
        return masked_logits, state

    def value_function(self):
        return tf.reshape(self._value_out, [-1])
