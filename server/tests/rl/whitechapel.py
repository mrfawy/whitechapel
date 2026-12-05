"""The game the trainer's tests train: Whitechapel, as an object and as a
training command's --game option names it."""

from rl.env import WhitechapelEnv
from rl.whitechapel_game import WhitechapelGame
from training.single_agent_env import SingleAgentEnv

GAME = WhitechapelGame()
GAME_OPTION = ["--game", "rl.whitechapel_game:WhitechapelGame"]


def whitechapelEnv(learner: SingleAgentEnv) -> WhitechapelEnv:
    """The Whitechapel env inside a learner's env (the trainer knows it as any game's)."""
    if not isinstance(learner.env, WhitechapelEnv):
        raise TypeError(f"not a Whitechapel env: {type(learner.env).__name__}")
    return learner.env
