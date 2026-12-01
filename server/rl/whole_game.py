"""One episode played to its end by two policies, as the league's matches, the
watch command and the tests play them."""

import random
from collections.abc import Callable

from rl.env import WhitechapelEnv
from rl.played_game import PlayedGame
from rl.policies import Policy
from rl.side import Side


def playWholeGame(
    env: WhitechapelEnv,
    jack: Policy,
    police: Policy,
    seed: int,
    onTurn: Callable[[WhitechapelEnv, Side], None] | None = None,
) -> PlayedGame:
    """Reset `env` with `seed` and play until the episode ends (one night or the
    whole game, as the env is set up). Both policies draw from one
    random.Random(seed), which starts each one's episode, Jack's first.
    `onTurn(env, side)` runs before each decision, e.g. to inspect the game."""
    env.reset(seed=seed)
    rng = random.Random(seed)
    players = {Side.jack: jack, Side.police: police}
    for player in players.values():
        player.startEpisode(rng)
    actions: list[tuple[Side, int]] = []
    rewards = dict.fromkeys(Side, 0.0)
    while not all(env.terminations.values()):
        side = env.agent_selection
        if onTurn is not None:
            onTurn(env, side)
        action = players[side].act(env, rng)
        actions.append((side, action))
        env.step(action)
        for s in Side:
            rewards[s] += env.rewards[s]
    end = env.infos[Side.jack]
    return PlayedGame(actions, rewards, end["outcome"], end["winner"])
