import ray
from ray.rllib.core.rl_module.marl_module import MultiAgentRLModuleSpec
from ray.rllib.core.rl_module.rl_module import SingleAgentRLModuleSpec
from ray.rllib.utils.typing import MultiAgentPolicyConfigDict
from ray.rllib.algorithms.ppo import PPO, PPOConfig

from cust_env.WhiteChapelEnv import WhiteChapelEnv
from ray.rllib.policy.policy import PolicySpec

from cust_env.net.jack.JackRLModule import JackRLModule
from cust_env.net.police.PoliceRLModule import PoliceRLModule


def getPolicies():
    policies: MultiAgentPolicyConfigDict = {
        "jack": PolicySpec(),
        "police": PolicySpec(),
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


def createConfig():
    policies, policies_mapping = getPolicies()
    conf = (
        PPOConfig()
        .rl_module(_enable_rl_module_api=True, rl_module_spec=getMARLModuleSpec())
        .environment(
            WhiteChapelEnv,
            env_config={"render_mode": None},  # human
            render_env=True,
            disable_env_checking=True,
            action_mask_key="action_mask",
        )
        .experimental(
            _disable_preprocessor_api=True,
            _disable_initialize_loss_from_dummy_batch=True,
        )  #  because preprocessing would flatten the observation dict of the environment.
        .framework("torch")
        .resources(num_gpus=0, num_gpus_per_worker=0)
        .rollouts(num_rollout_workers=1, num_envs_per_worker=1)
        .training(_enable_learner_api=True, lr=1e-3)
        .multi_agent(policies=policies, policy_mapping_fn=policies_mapping)
    )

    return conf


def train():
    ray.init(local_mode=True)  # no cluster

    algo = createConfig().build()
    algo.train()

    ray.shutdown()


def watch():
    # ray.init(local_mode=True)  # no cluster
    conf = createConfig()
    algo = conf.build()

    conf["env_config"]["render_mode"] = "human"
    env = WhiteChapelEnv(conf["env_config"])
    obs, info = env.reset()
    done = False
    while not done:
        agent = env.getAgent()
        action = algo.get_policy(agent).compute_single_action(obs[agent], explore=True)[
            0
        ]
        next_obs, reward, termenated, truncated, _ = env.step({agent: action})
        # observations contain original observations and the action mask
        # reward is random and irrelevant here and therefore not printed
        obs = next_obs
        done = termenated["__all__"]

    # ray.shutdown()


if __name__ == "__main__":
    import Game as g

    g.setupLogger()
    # train()
    watch()
