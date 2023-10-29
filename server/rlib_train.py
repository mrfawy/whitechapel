from typing import Dict
import ray
from ray import train as tr
from ray import tune
from ray.rllib.algorithms.ppo.ppo_torch_policy import PPOTorchPolicy
from ray.rllib.core.rl_module.marl_module import MultiAgentRLModuleSpec
from ray.rllib.core.rl_module.rl_module import SingleAgentRLModuleSpec
from ray.rllib.utils.typing import MultiAgentPolicyConfigDict
from ray.rllib.algorithms.ppo import PPO, PPOConfig
from ray.rllib.algorithms.algorithm import Algorithm
from ray.rllib.algorithms.callbacks import DefaultCallbacks

from cust_env.WhiteChapelEnv import WhiteChapelEnv
from ray.rllib.policy.policy import PolicySpec

from cust_env.net.jack.JackRLModule import JackRLModule
from cust_env.net.police.PoliceRLModule import PoliceRLModule


def getPolicies():
    policies: MultiAgentPolicyConfigDict = {
        "jack": PolicySpec(policy_class=PPOTorchPolicy),
        "police": PolicySpec(policy_class=PPOTorchPolicy),
    }
    policy_mapping_fn = lambda agent_id, episode, **kwargs: agent_id
    return policies, policy_mapping_fn


def getMARLModuleSpec() -> MultiAgentRLModuleSpec:
    spec = MultiAgentRLModuleSpec(
        module_specs={
            "jack": SingleAgentRLModuleSpec(
                module_class=JackRLModule,
            ),
            "police": SingleAgentRLModuleSpec(
                module_class=PoliceRLModule,
            ),
        },
    )

    return spec


def createConfig(isRemote: bool):
    policies, policies_mapping = getPolicies()
    conf = (
        PPOConfig()
        .rl_module(_enable_rl_module_api=True, rl_module_spec=getMARLModuleSpec())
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
        .training(_enable_learner_api=True, lr=1e-5)
        .multi_agent(
            policies=policies,
            policy_mapping_fn=policies_mapping,
            policies_to_train=["jack"],
        )
        .callbacks(SelfPlayCallback)
    )
    if isRemote:
        conf = conf.resources(
            num_gpus=2, num_cpus_per_worker=2, num_gpus_per_learner_worker=1
        ).rollouts(num_rollout_workers=200, num_envs_per_worker=2)

    else:  # local mode
        conf = conf.resources(num_gpus=0, num_cpus_per_worker=1).rollouts(
            num_rollout_workers=4, num_envs_per_worker=1
        )
    return conf


class SelfPlayCallback(DefaultCallbacks):
    def __init__(self):
        super().__init__()

    def on_train_result(self, *, algorithm, result, **kwargs):
        # print(algorithm)
        # print(result)
        pass


def train(config):
    stop = {
        "episode_reward_mean": 7,
        # "timesteps_total": 1e5,
        # "training_iteration": 2,
    }
    #algo=config.build().train()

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
    # algo.get_policy(pol).export_model("abc")
    # print(f"policy:{pol}")


def watch(config):
    algo = config.build()

    config["env_config"]["render_mode"] = "human"
    env = WhiteChapelEnv(config["env_config"])
    obs, info = env.reset()
    done = False
    while not done:
        agent = env.getAgent()
        action = algo.get_policy(agent).compute_single_action(obs[agent], explore=True)[
            0
        ]
        next_obs, _, termenated, _, _ = env.step({agent: action})
        obs = next_obs
        done = termenated["__all__"]


if __name__ == "__main__":
    import Game as g

    g.setupLogger()

    import argparse

    parser = argparse.ArgumentParser(description="List fish in aquarium.")
    parser.add_argument("--watch", default=False, action="store_true")
    parser.add_argument("--remote", default=False, action="store_true")
    args = parser.parse_args()

    if args.remote:
        ray.init(address="auto")
    else:
        ray.init(address="local")

    config = createConfig(isRemote=args.remote)
    if args.watch:
        watch(config)
    else:
        train(config)
        ray.shutdown()
