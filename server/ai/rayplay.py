""" RLLib to view trained agents playing """
import argparse
import os
from pathlib import Path

import pickle
import ray

from ray.rllib.models import ModelCatalog
from ray.tune.registry import register_env

from ray.rllib.algorithms.ppo import PPO, PPOConfig

from ChapelPoliceEnv import ChapelPoliceEnv

parser = argparse.ArgumentParser(
    description="Render pretrained policy loaded from checkpoint"
)
parser.add_argument(
    "checkpoint_path",
    help="Path to the checkpoint. This path will likely be something like this: `~/ray_results/.../PPO/../checkpoint_000050/checkpoint-50`",
)

args = parser.parse_args()

checkpoint_path = os.path.expanduser(args.checkpoint_path)
params_path = Path(checkpoint_path).parent / "params.pkl"

alg_name = "PPO"

from ActionMaskModel import ActionMaskModel

ModelCatalog.register_custom_model("my-model", ActionMaskModel)


def env_creator():
    env = ChapelPoliceEnv(None)
    return env


config = PPOConfig().to_dict()

register_env("whitechapel", lambda config: env_creator())

env = env_creator()

with open(params_path, "rb") as f:
    config = pickle.load(f)
    # num_workers not needed since we are not training
    del config["num_workers"]
    del config["num_gpus"]

# check https://medium.com/@jmugan/rllib-for-deep-hierarchical-multiagent-reinforcement-learning-6aa96cdee154
ray.init(num_cpus=8, num_gpus=0)
ppoAgent = PPO(env="whitechapel", config=config)
ppoAgent.restore(checkpoint_path)

agents = ["jack"]
for policeId in [p["id"] for p in env.game.getPoliceList()]:
    agents.append(policeId)
reward_sums = {a: 0 for a in agents}
reward_sums["jack"] = 0
i = 0
env.reset()

for agent in agents:
    observation, reward, termination, truncation, info = env.getObservation()
    obs = observation["observation"]
    reward_sums[agent] += reward
    if termination or truncation:
        action = None
    else:
        policy = ppoAgent.get_policy(agent)
        print(f"policy:{policy}")
        batch_obs = {
            "obs": {
                "observation": np.expand_dims(observation["observation"], 0),
                "action_mask": np.expand_dims(observation["action_mask"], 0),
            }
        }
        batched_action, state_out, info = policy.compute_actions_from_input_dict(
            batch_obs
        )
        single_action = batched_action[0]
        action = single_action

    env.step(action)
    i += 1
    env.render()

print("rewards:")
print(reward_sums)
