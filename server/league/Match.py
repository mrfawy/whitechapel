import logging
import math
from ray.rllib.algorithms.algorithm_config import AlgorithmConfig

from ray.rllib.algorithms.callbacks import DefaultCallbacks

from cust_env.WhiteChapelEnv import WhiteChapelEnv
from league.JackPlayer import JackPlayer
from league.PolicePlayer import PolicePlayer
import sys

from league.RLibTrainer import PolicyType, RLibTrainer

logging.basicConfig(
    filename="log.log",
    level=logging.INFO,
)
logging.getLogger().addHandler(logging.StreamHandler(sys.stdout))


class EvaluationCallBack(DefaultCallbacks):
    """docstring for EvaluationCallBack"""

    def __init__(self):
        super(EvaluationCallBack, self).__init__()

    def on_evaluate_start(self, *, algorithm, **kwargs) -> None:
        jackId = algorithm.config["callback_conf"]["jack_id"]
        policeId = algorithm.config["callback_conf"]["police_id"]
        print(f"xxxxxxxxxxxxxxxxxxx{jackId} vs{policeId}")
        return super().on_evaluate_start(algorithm=algorithm, **kwargs)


def eval(config: AlgorithmConfig):
    # config["env_config"]["render_mode"] = "human"
    config = config.evaluation(
        evaluation_duration=5, evaluation_num_workers=2
    ).callbacks(EvaluationCallBack)
    config["callback_conf"] = {}
    config["callback_conf"]["jack_id"] = "123"
    config["callback_conf"]["police_id"] = "321"
    res = config.build().evaluate()
    print(res)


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
        res = config.build().evaluate()

        rews, lens = result["rews"], result["lens"]
        logging.info(f"Final Reward:{rews}")
        logging.info(f"Length:{lens}")
        jackWonFreq = sum([1 for r in result["rews"][:, 0] if r > 0])
        # jack won in k games (treated as a single game)
        score = 1 if jackWonFreq > self.num_env // 2 else 0
        return score


if __name__ == "__main__":
    m = Match(None, None)
    m.EloRating(1613, 1388, 1)
