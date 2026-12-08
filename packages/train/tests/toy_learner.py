"""The toy env inside a learner's env, for the trainer's tests."""

from whitechapel.toy.toy_env import ToyEnv
from whitechapel.train.single_agent_env import SingleAgentEnv


def toyEnv(learner: SingleAgentEnv) -> ToyEnv:
    """The toy env inside a learner's env (the trainer knows it as any game's)."""
    if not isinstance(learner.env, ToyEnv):
        raise TypeError(f"not a toy env: {type(learner.env).__name__}")
    return learner.env
