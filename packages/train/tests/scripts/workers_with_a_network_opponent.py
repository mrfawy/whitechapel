"""Training workers playing against a network opponent, after the parent process
has used PyTorch itself (as the league does in its bootstrap).

Run by packages/train/tests/test_train.py::test_workers_with_a_network_opponent_do_not_hang
in its own process, so a hang shows up as a timeout. With forked workers this
used to hang: a worker could wait forever on a PyTorch lock copied from the
parent while it was held. Prints "finished" when the workers played through.

    uv run --all-packages python packages/train/tests/scripts/workers_with_a_network_opponent.py <checkpoint>
"""

import functools
import logging
import sys
from pathlib import Path

import numpy as np

from thoth.agents.checkpoint import Checkpoint
from thoth.agents.networks import NetworkSpec, batch
from thoth.train.env_settings import EnvSettings
from thoth.train.envs import vectorEnv
from thoth.train.policy_mix import PolicyMix
from thoth.train.single_agent_env import SingleAgentEnv
from thoth.train.weighted_opponent import WeightedOpponent
from toychase.toy_env import ToyEnv
from toychase.toy_game import ToyGame
from toychase.toy_side import ToySide


def main(checkpoint: Path):
    logging.disable(logging.WARNING)
    game = ToyGame()
    env = ToyEnv(trail=True)
    network = NetworkSpec.of("gnn", hidden=16, layers=2)
    actor, critic = network.build(
        env.observation_space(ToySide.chaser), int(env.action_space(ToySide.chaser).n), game.graph(ToySide.chaser)
    )
    env.reset(seed=1)
    for _ in range(3):  # the parent uses PyTorch first
        actor(batch(env.observe(ToySide.chaser)))
    Checkpoint.of(ToySide.chaser, network, actor, critic, {}).save(checkpoint)

    opponent = PolicyMix.of(game, ToySide.chaser, [WeightedOpponent(str(checkpoint))])
    makeEnv = functools.partial(SingleAgentEnv, game, ToySide.runner, [opponent], EnvSettings("short"))
    envs = vectorEnv(makeEnv, 2)
    obs, _ = envs.reset()
    for _ in range(10):
        actions = np.array([int(np.flatnonzero(o["action_mask"])[0]) for o in obs])
        obs, _, done, _, _ = envs.step(actions)
        if done.any():
            obs, _ = envs.reset()
    envs.close()
    print("finished")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
