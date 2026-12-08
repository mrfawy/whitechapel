import random
from collections.abc import Callable, Mapping
from typing import Any, TypeVar

from pettingzoo import AECEnv

from whitechapel.core.played_episode import PlayedEpisode
from whitechapel.core.policy import Policy

EnvT = TypeVar("EnvT", bound=AECEnv)


def playEpisode(
    env: EnvT,
    players: Mapping[Any, Policy],
    seed: int,
    onTurn: Callable[[EnvT, Any], None] | None = None,
) -> PlayedEpisode:
    """Reset `env` with `seed` and play until every side's episode is over.
    `players` maps each side to its policy, in the game's order of sides: every
    policy draws from one random.Random(seed), which starts each one's episode in
    that order. `onTurn(env, side)` runs before each decision, e.g. to inspect the game."""
    env.reset(seed=seed)
    rng = random.Random(seed)
    for player in players.values():
        player.startEpisode(rng)
    actions: list[tuple[Any, int]] = []
    rewards = dict.fromkeys(players, 0.0)
    while not all(env.terminations.values()):
        side = env.agent_selection
        if onTurn is not None:
            onTurn(env, side)
        action = players[side].act(env, rng)
        actions.append((side, action))
        env.step(action)
        for s in players:
            rewards[s] += env.rewards[s]
    return PlayedEpisode(actions, rewards)
