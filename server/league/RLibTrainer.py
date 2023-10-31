from enum import Enum
from typing import Optional
from ray.rllib.algorithms.algorithm_config import AlgorithmConfig
from ray.rllib.algorithms.ppo import PPOConfig
from ray.rllib.algorithms.ppo.ppo_torch_policy import PPOTorchPolicy
from ray.rllib.core.rl_module.marl_module import MultiAgentRLModuleSpec
from ray.rllib.core.rl_module.rl_module import SingleAgentRLModuleSpec
from ray.rllib.policy.policy import PolicySpec
from ray.rllib.utils.typing import MultiAgentPolicyConfigDict
from cust_env.WhiteChapelEnv import WhiteChapelEnv

from cust_env.net.jack.JackRLModule import JackRLModule
from cust_env.net.police.PoliceRLModule import PoliceRLModule
from league.Player import Player
from league.PolicyType import PolicyType
from league.SelfPlayCallback import SelfPlayCallback

from ray import train as tr
from ray import tune


class RLibTrainer:
    def __init__(self):
        super(RLibTrainer, self).__init__()

    def getPolicies(self):
        policies: MultiAgentPolicyConfigDict = {
            PolicyType.jack: PolicySpec(policy_class=PPOTorchPolicy),
            PolicyType.police: PolicySpec(policy_class=PPOTorchPolicy),
        }
        policy_mapping_fn = lambda agent_id, episode, **kwargs: agent_id
        return policies, policy_mapping_fn

    def getMARLModuleSpec(self) -> MultiAgentRLModuleSpec:
        spec = MultiAgentRLModuleSpec(
            module_specs={
                PolicyType.jack: SingleAgentRLModuleSpec(
                    module_class=JackRLModule,
                ),
                PolicyType.police: SingleAgentRLModuleSpec(
                    module_class=PoliceRLModule,
                ),
            },
        )

        return spec

    def createConfig(self, isRemote: bool) -> AlgorithmConfig:
        policies, policies_mapping = self.getPolicies()
        conf = (
            PPOConfig()
            .rl_module(
                _enable_rl_module_api=True, rl_module_spec=self.getMARLModuleSpec()
            )
            .environment(
                WhiteChapelEnv,
                env_config={"render_mode": None},  # human
                render_env=True,
                disable_env_checking=False,
                action_mask_key="action_mask",
            )
            .experimental(
                _disable_preprocessor_api=True,
            )  # because preprocessing would flatten the observation dict of the environment.
            .framework("torch")
            .training(
                _enable_learner_api=True,
                lr=1e-5,
                model={"max_seq_len": 2, "use_lstm": True},
            )
            .multi_agent(
                policies=policies,
                policy_mapping_fn=policies_mapping,
                # policies_to_train=["jack"],
            )
        )
        if isRemote:
            conf = conf.resources(
                num_gpus=2, num_cpus_per_worker=40, num_gpus_per_learner_worker=2
            ).rollouts(num_rollout_workers=2, num_envs_per_worker=40)

        else:  # local mode
            conf = conf.resources(num_gpus=0, num_cpus_per_worker=1).rollouts(
                num_rollout_workers=0, num_envs_per_worker=1
            )
        return conf

    # train certain agent till a stop criteria, will use callback to add better models to bank
    def train(
        self,
        isRemote: bool,
        trainablePolicy: PolicyType,
        pretrainedPlayer: Optional[Player] = None,
    ):
        config = self.createConfig(isRemote)
        config = config.multi_agent(policies_to_train=[trainablePolicy])
        if pretrainedPlayer:
            config["callback_conf"] = {"player": pretrainedPlayer}
        config = config.callbacks(SelfPlayCallback)

        stop = {
            # "episode_reward_mean": 7,
            # "timesteps_total": 1e5,
            "training_iteration": 1,
        }
        algo = config.build().train()

        results = tune.Tuner(
            "PPO",
            param_space=config.to_dict(),
            run_config=tr.RunConfig(
                stop=stop,
                checkpoint_config=tr.CheckpointConfig(checkpoint_at_end=True),
                verbose=1,
                progress_reporter=tune.CLIReporter(
                    metric_columns={
                        "training_iteration": "iter",
                        "time_total_s": "time_total_s",
                        "timesteps_total": "ts",
                        "episodes_this_iter": "train_episodes",
                    },
                    sort_by_metric=True,
                ),
            ),
        ).fit()

        # best_checkpoint = results.get_best_result(
        #     metric="episode_reward_mean", mode="max"
        # ).checkpoint
        # algo = Algorithm.from_checkpoint(best_checkpoint)
        # pol = config.policies_to_train[0]
        # print(f"policy:{pol}")
        # mb = ModelBank()
        # id = str(uuid4())
        # algo.get_policy(pol).export_model(f"{mb.jackPath}/{id}")

        return results
