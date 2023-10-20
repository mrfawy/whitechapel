import logging
import os
from typing import Optional, Tuple
from tianshou.env.pettingzoo_env import PettingZooEnv
from tianshou.trainer.onpolicy import OnpolicyTrainer

import torch
from tianshou.data import Collector, VectorReplayBuffer
from tianshou.env import DummyVectorEnv, SubprocVectorEnv
from tianshou.policy import BasePolicy, PPOPolicy, MultiAgentPolicyManager
from tianshou.trainer import onpolicy_trainer
from tianshou.utils import TensorboardLogger
from torch.utils.tensorboard import SummaryWriter

from WhiteChapelEnv import WhiteChapelEnv
from cust_env.ModelBank import ModelBank
from cust_env.PolicyFactory import PolicyFactory
from cust_env.adapter.JackAdapter import JackAdapter
from cust_env.adapter.PoliceAdapter import PoliceAdapter
from events.GameEvent import ActorType
from Game import Game

from enum import IntEnum

from uuid import uuid4


class TrainableAgent(IntEnum):
    jack = 0
    police = 1


class Trainer:
    def __init__(self, agentToTrain: TrainableAgent):
        super(Trainer).__init__()

        self.agentToTrain: TrainableAgent = agentToTrain
        self.trainableAgentID = str(uuid4())

        self.buffer_size: int = int(4096)
        self.lr = 1e-4
        self.max_epoch = 10
        self.step_per_epoch = int(1e6)
        self.repeat_per_collect = 10

        self.step_per_collect = int(2048)
        self.batch_size = 64

        self.env_train_num = 4
        self.env_test_num = 4

        self.win_rate = 0.7  # the expected winning rate: Optimal policy can get 0.7

        self.logdir = "log"

        # the learned agent plays as the agent_id-th player. Choices are 1 and 2.",
        self.agent_id = None

        self.jack_path = None
        self.police_path = None
        self.device = "cuda" if torch.cuda.is_available() else "cpu"

        self.modelBank = ModelBank()

    def get_agents(
        self,
        jack_pol_id: Optional[str] = None,
        police_pol_id: Optional[str] = None,
    ) -> BasePolicy:
        agent_jack = self.modelBank.loadJack(jack_pol_id)
        agent_police = self.modelBank.loadPolice(police_pol_id)

        # follow enum order of TrainableAgent
        agents = [agent_jack, agent_police]
        policy = MultiAgentPolicyManager(agents, self.get_env())
        return policy

    def get_env(self, render_mode: str = None):
        raw = WhiteChapelEnv(render_mode)
        return PettingZooEnv(raw)

    def save_best_fn(self, policy):
        if self.agentToTrain == TrainableAgent.jack:
            self.modelBank.storeJack(self.trainableAgentID, policy.policies["jack"])
        else:
            self.modelBank.storePolice(self.trainableAgentID, policy.policies["police"])

    def stop_fn(self, mean_rewards):
        return mean_rewards >= self.win_rate

    def reward_metric(self, rews):
        return rews[:, int(self.agentToTrain)]

    def getLogger(self):
        path = f"{self.logdir}/{self.agentToTrain}/{self.trainableAgentID}"
        os.makedirs(path, exist_ok=True)
        writer = SummaryWriter(path)
        writer.add_text("args", str(self))
        logger = TensorboardLogger(writer)
        return logger

    def train_agent(
        self,
        jack_pol_id: Optional[str] = None,
        police_pol_id: Optional[str] = None,
    ) -> Tuple[dict, BasePolicy]:
        # ======== environment setup =========
        train_envs = SubprocVectorEnv([self.get_env for _ in range(self.env_train_num)])
        test_envs = DummyVectorEnv([self.get_env for _ in range(self.env_test_num)])

        # ======== agent setup =========
        policy = self.get_agents(
            jack_pol_id,
            police_pol_id,
        )

        # ======== collector setup =========
        buffer = VectorReplayBuffer(self.buffer_size, buffer_num=self.env_train_num)
        train_collector = Collector(policy, train_envs, buffer)
        test_collector = Collector(policy, test_envs)

        # trainer
        result = OnpolicyTrainer(
            policy,
            train_collector,
            test_collector,
            max_epoch=self.max_epoch,
            step_per_epoch=self.step_per_epoch,
            repeat_per_collect=self.repeat_per_collect,
            episode_per_test=self.env_test_num,
            batch_size=self.batch_size,
            step_per_collect=self.step_per_collect,
            stop_fn=self.stop_fn,
            save_best_fn=self.save_best_fn,
            logger=self.getLogger(),
            test_in_train=False,
            reward_metric=self.reward_metric,
        ).run()

        return result, policy

    # ======== a test function that tests a pre-trained agent ======
    def watch(
        self,
        jack_pol_id: Optional[str] = None,
        police_pol_id: Optional[str] = None,
    ) -> None:
        env = DummyVectorEnv([lambda: self.get_env(render_mode="human")])
        policy = self.get_agents(jack_pol_id, police_pol_id)
        policy.eval()
        collector = Collector(policy, env)
        result = collector.collect(n_episode=5)
        rews, lens = result["rews"], result["lens"]
        logging.info(f"Final Reward:{rews}")
        logging.info(f"Length:{lens}")


if __name__ == "__main__":
    # train the agent and watch its performance in a match!

    import Game

    # Game.setupLogger()
    trainer = Trainer(TrainableAgent.jack)
    result, agent = trainer.train_agent()
    print("================= trianing done ===========================")
    # trainer.watch(None, None)
