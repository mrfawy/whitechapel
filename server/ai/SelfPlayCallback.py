from ray.rllib.algorithms.callbacks import DefaultCallbacks
from ray.rllib.utils.typing import AgentID, EnvType, PolicyID
from ray.rllib.policy import Policy
from typing import TYPE_CHECKING, Dict, Optional, Tuple, Union
from ray.rllib.evaluation.episode import Episode
from ray.rllib.evaluation.episode_v2 import EpisodeV2

from ray.tune.callback import Callback

#ref: https://github.com/ray-project/ray/blob/master/rllib/examples/restore_1_of_n_agents_from_checkpoint.py
class SelfPlayCallback(DefaultCallbacks):
    def on_algorithm_init(self, *, algorithm: "Algorithm", **kwargs) -> None:
        # best_checkpoint = results.get_best_result().checkpoint
        # print(f".. best checkpoint was: {best_checkpoint}")
        # policy_0_checkpoint = os.path.join(
        #     best_checkpoint.to_directory(), "policies/policy_0"
        # )
        # restored_policy_0 = Policy.from_checkpoint(policy_0_checkpoint)
        # algorithm.set_weights({"policy_0": restored_policy_0.get_weights()})
        print("inside on_algorithm_init")

class SelfPlayTuneCallback(Callback):
    def on_trial_result(self, iteration, trials, trial, result,
                    **info):
        print(f"Got result: {result['metric']}")
