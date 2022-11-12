from ray.rllib.policy.policy import Policy


class RandomPolicy(Policy):
    """Hand-coded policy that returns random actions."""

    def compute_actions(
        self,
        obs_batch,
        state_batches=None,
        prev_action_batch=None,
        prev_reward_batch=None,
        info_batch=None,
        episodes=None,
        **kwargs
    ):
        print(f"RANDOM: compute_Actions obs_batch[0]: {obs_batch[0]}")
        """Compute actions on a batch of observations."""
        return [self.action_space.sample() for _ in obs_batch], [], {}

    def get_weights(self):
        return None

    def set_weights(self, weights):
        pass

    def learn_on_batch(self, samples):
        """No learning."""
        return {}
