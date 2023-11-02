import gymnasium
from ray.rllib.algorithms.ppo.torch.ppo_torch_rl_module import PPOTorchRLModule
from ray.rllib.core.models.configs import ActorCriticEncoderConfig, MLPHeadConfig
from ray.rllib.core.rl_module.rl_module import RLModuleConfig
from ray.rllib.models.torch.torch_distributions import TorchCategorical

from cust_env.net.jack.JackEncoder import JackEncoderConfig
from ray.rllib.policy.sample_batch import SampleBatch
import torch
from ray.rllib.utils.torch_utils import FLOAT_MIN

from cust_env.net.jack.MaskedRLModule import MaskedRLModule


# REF: https://github.com/ray-project/ray/blob/b46c7ccd461e4ad2b4b5b4206ced4f1b7ba6bae2/rllib/examples/rl_module/action_masking_rlm.py
class JackRLModule(MaskedRLModule):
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
            hidden_layer_dims=[512, 512, 256, 256, 128],
            hidden_layer_activation="relu",
            # final output layer with no activation (linear)
            output_layer_dim=int(self.config.action_space.n),
            output_layer_activation="linear",
        )

        vf_config = MLPHeadConfig(
            input_dims=encoderConfig.output_dims,
            hidden_layer_dims=[256, 256, 128, 128, 32],
            hidden_layer_activation="relu",
            # final output layer with no activation (linear)
            output_layer_activation="linear",
            output_layer_dim=1,
        )

        self.pi = pi_config.build(framework="torch")
        self.vf = vf_config.build(framework="torch")

        self.action_dist_cls = TorchCategorical
