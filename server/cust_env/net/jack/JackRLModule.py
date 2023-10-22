import gymnasium
from ray.rllib.algorithms.ppo.torch.ppo_torch_rl_module import PPOTorchRLModule
from ray.rllib.core.models.configs import ActorCriticEncoderConfig, MLPHeadConfig
from ray.rllib.core.rl_module.rl_module import RLModuleConfig
from ray.rllib.models.torch.torch_distributions import TorchCategorical

from cust_env.net.jack.JackEncoder import JackEncoderConfig
from ray.rllib.policy.sample_batch import SampleBatch
import torch
from ray.rllib.utils.torch_utils import FLOAT_MIN


# REF: https://github.com/ray-project/ray/blob/b46c7ccd461e4ad2b4b5b4206ced4f1b7ba6bae2/rllib/examples/rl_module/action_masking_rlm.py
class JackRLModule(PPOTorchRLModule):
    def __init__(self, config: RLModuleConfig):
        if not isinstance(config.observation_space, gymnasium.spaces.Dict):
            raise ValueError(
                "This model requires the environment to provide a "
                "gym.spaces.Dict observation space."
            )
        # We need to adjust the observation space for this RL Module so that, when
        # building the default models, the RLModule does not "see" the action mask but
        # only the original observation space without the action mask. This tricks it
        # into building models that are compatible with the original observation space.
        config.observation_space = config.observation_space["observations"]

        # The PPORLModule, in its constructor, will build models for the modified
        # observation space.
        super().__init__(config)

    def setup(self):
        encoderConfig = JackEncoderConfig()
        # Since we want to use PPO, which is an actor-critic algorithm, we need to
        # use an ActorCriticEncoderConfig to wrap the base encoder config.
        actor_critic_encoder_config = ActorCriticEncoderConfig(
            base_encoder_config=encoderConfig, shared=True
        )

        self.encoder = actor_critic_encoder_config.build(framework="torch")

        pi_config = MLPHeadConfig(
            input_dims=encoderConfig.output_dims,
            hidden_layer_dims=[128, 128],
            hidden_layer_activation="relu",
            # final output layer with no activation (linear)
            output_layer_dim=int(self.config.action_space.n),
            output_layer_activation="linear",
        )

        vf_config = MLPHeadConfig(
            input_dims=encoderConfig.output_dims,
            hidden_layer_dims=[8, 8],
            hidden_layer_activation="relu",
            # final output layer with no activation (linear)
            output_layer_activation="linear",
            output_layer_dim=1,
        )

        self.pi = pi_config.build(framework="torch")
        self.vf = vf_config.build(framework="torch")

        self.action_dist_cls = TorchCategorical

    def mask_forward(self, forward_fn, batch, **kwargs):
        self._check_batch(batch)

        # Extract the available actions tensor from the observation.
        action_mask = batch[SampleBatch.OBS]["action_mask"]

        # Modify the incoming batch so that the default models can compute logits and
        # values as usual.
        batch[SampleBatch.OBS] = batch[SampleBatch.OBS]["observations"]

        outputs = forward_fn(batch, **kwargs)

        # Mask logits
        logits = outputs[SampleBatch.ACTION_DIST_INPUTS]
        # Convert action_mask into a [0.0 || -inf]-type mask.
        inf_mask = torch.clamp(torch.log(action_mask), min=FLOAT_MIN)
        masked_logits = logits + inf_mask

        # Replace original values with masked values.
        outputs[SampleBatch.ACTION_DIST_INPUTS] = masked_logits
        return outputs

    def _forward_inference(self, batch, **kwargs):
        return self.mask_forward(super()._forward_inference, batch, **kwargs)

    def _forward_train(self, batch, *args, **kwargs):
        return self.mask_forward(super()._forward_train, batch, **kwargs)

    def _forward_exploration(self, batch, *args, **kwargs):
        return self.mask_forward(super()._forward_exploration, batch, **kwargs)

    def _check_batch(self, batch):
        """Check whether the batch contains the required keys."""
        if "action_mask" not in batch[SampleBatch.OBS]:
            raise ValueError(
                "Action mask not found in observation. This model requires "
                "the environment to provide observations that include an "
                "action mask (i.e. an observation space of the Dict space "
                "type that looks as follows: \n"
                "{'action_mask': Box(0.0, 1.0, shape=(self.action_space.n,)),"
                "'observations': <observation_space>}"
            )
        if "observations" not in batch[SampleBatch.OBS]:
            raise ValueError(
                "Observations not found in observation.This model requires "
                "the environment to provide observations that include a "
                " (i.e. an observation space of the Dict space "
                "type that looks as follows: \n"
                "{'action_mask': Box(0.0, 1.0, shape=(self.action_space.n,)),"
                "'observations': <observation_space>}"
            )
