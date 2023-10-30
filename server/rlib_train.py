import ray

from cust_env.WhiteChapelEnv import WhiteChapelEnv
from league.LeagueTrainer import LeagueTrainer
from league.RLibTrainer import RLibTrainer


def train(isRemote: bool):
    LeagueTrainer(isRemote).train()
    # best_checkpoint = results.get_best_result(
    #     metric="episode_reward_mean", mode="max"
    # ).checkpoint
    # algo = Algorithm.from_checkpoint(best_checkpoint)
    # pol = config.policies_to_train[0]
    # print(f"policy:{pol}")
    # mb = ModelBank()
    # id = str(uuid4())
    # algo.get_policy(pol).export_model(f"{mb.jackPath}/{id}")


def watch(isRemote: bool):
    trainer: RLibTrainer = RLibTrainer()
    config = trainer.createConfig(isRemote)
    algo = config.build()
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

    if args.watch:
        watch(args.remote)
    else:
        train(args.remote)
        ray.shutdown()
