import logging
from ray.rllib.algorithms.callbacks import DefaultCallbacks

from uuid import uuid4
from league.ModelBank import ModelBank
import league.JackPlayer as jp
import league.PolicePlayer as pp
import random


class SelfPlayCallback(DefaultCallbacks):
    def __init__(self):
        super().__init__()

    # store to bank if trained a good policy
    def exportBestTrainedPolicy(self, algorithm, result):
        for pol in algorithm.config.policies_to_train:
            thresholds = {"jack": -100, "police": -100}

            # trainable policy exceeds threshold, add it to the bank
            if result["policy_reward_mean"][pol] >= thresholds[pol]:
                id = str(uuid4())
                w = algorithm.get_policy(pol).model.state_dict()
                if pol == "jack":
                    player = jp.JackPlayer(id, state_dict=w)
                else:
                    player = pp.PolicePlayer(id, state_dict=w)

                player.persist()
                logging.info(
                    f"=========================exported policy {pol} ->{player.id}========================"
                )

    # sample fixed opponent from bank
    def sampleOpponentPolicy(self, algorithm):
        for p in algorithm.config.policies.keys():
            # it's a fixed policy
            if p not in algorithm.config.policies_to_train:
                if p == "police":
                    id = random.choice(ModelBank().listStoredPoliceIds())
                    w = pp.PolicePlayer(id).state_dict
                else:
                    id = random.choice(ModelBank().listStoredJackIds())
                    w = jp.JackPlayer(id).state_dict

                if w:
                    algorithm.get_policy(p).model.load_state_dict(w)
                    algorithm.workers.sync_weights()
                    logging.info(f"XXXXXXXXXX  sampled from bank:{id}->{p}")
                else:
                    logging.info(
                        f"XXXXXXXXXX  Nothing in bank, skipping sampling for policy:{p}"
                    )

    def on_train_result(self, *, algorithm, result, **kwargs):
        self.exportBestTrainedPolicy(algorithm, result)

    def on_algorithm_init(self, *, algorithm, **kwargs) -> None:
        self.sampleOpponentPolicy(algorithm)
