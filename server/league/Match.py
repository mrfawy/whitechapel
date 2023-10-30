import logging
from random import random
from ray.rllib.algorithms.callbacks import DefaultCallbacks

from league.JackPlayer import JackPlayer
from league.PolicePlayer import PolicePlayer

from league.RLibTrainer import PolicyType, RLibTrainer


class EvaluationCallBack(DefaultCallbacks):
    """docstring for EvaluationCallBack"""

    def __init__(self):
        super(EvaluationCallBack, self).__init__()

    def on_evaluate_start(self, *, algorithm, **kwargs) -> None:
        jack = algorithm.config["callback_conf"][PolicyType.jack]
        police = algorithm.config["callback_conf"][PolicyType.police]
        print(f"xxxxxxxxxxxxxxxxxxx{jack} vs{police}")
        return super().on_evaluate_start(algorithm=algorithm, **kwargs)


class Match:
    def __init__(
        self,
        jack: JackPlayer,
        police: PolicePlayer,
        isRemote: bool,
        trainer: RLibTrainer,
    ):
        super(Match, self).__init__()
        self.jack = jack
        self.police = police
        self.isRemote = isRemote
        self.trainer = trainer

        self.num_env = 5

    def play(self):
        config = self.trainer.createConfig(self.isRemote)
        # config["env_config"]["render_mode"] = "human"
        config = config.evaluation(
            evaluation_duration=self.num_env, evaluation_num_workers=2
        ).callbacks(EvaluationCallBack)
        config["callback_conf"] = {}
        config["callback_conf"][PolicyType.jack] = self.jack
        config["callback_conf"][PolicyType.police] = self.police
        # res = config.build().evaluate()

        # todo: calculate score from actual results, for now just flip a coin
        score = 1 if random() > 0.5 else 0
        # rews, lens = result["rews"], result["lens"]
        # logging.info(f"Final Reward:{rews}")
        # logging.info(f"Length:{lens}")
        # jackWonFreq = sum([1 for r in result["rews"][:, 0] if r > 0])
        # # jack won in k games (treated as a single game)
        # score = 1 if jackWonFreq > self.num_env // 2 else 0
        return score
