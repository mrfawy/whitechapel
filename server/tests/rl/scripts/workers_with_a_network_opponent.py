"""Training workers playing against a network opponent, after the parent process
has used PyTorch itself (as the league does in its bootstrap).

Run by tests/rl/test_train.py::test_workers_with_a_network_opponent_do_not_hang
in its own process, so a hang shows up as a timeout. With forked workers this
used to hang: a worker could wait forever on a PyTorch lock copied from the
parent while it was held. Prints "finished" when the workers played through.

    cd server
    PYTHONPATH=. uv run --group train python tests/rl/scripts/workers_with_a_network_opponent.py <checkpoint>
"""

import functools
import logging
import sys
from pathlib import Path

import numpy as np

from agents import makePolicy
from agents.checkpoint import Checkpoint
from agents.networks import NetworkKind, NetworkSpec, batch
from rl.env import WhitechapelEnv
from rl.graph import graphSpec
from rl.side import Side
from rl.whitechapel_game import WhitechapelGame
from training.envs import vectorEnv
from training.single_agent_env import SingleAgentEnv


def main(checkpoint: Path):
    logging.disable(logging.WARNING)
    env = WhitechapelEnv()
    network = NetworkSpec(NetworkKind.gnn, hidden=16, layers=2)
    actor, critic = network.build(
        env.observation_space(Side.police), int(env.action_space(Side.police).n), graphSpec(Side.police)
    )
    env.reset(seed=1)
    for _ in range(3):  # the parent uses PyTorch first
        actor(batch(env.observe(Side.police)))
    Checkpoint.of(Side.police, network, actor, critic, {}).save(checkpoint)

    game = WhitechapelGame()
    makeEnv = functools.partial(
        SingleAgentEnv, game, Side.jack, makePolicy(game, Side.police, str(checkpoint)), "night"
    )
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
