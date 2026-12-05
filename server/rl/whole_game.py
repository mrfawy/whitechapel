"""One episode played to its end by two policies, as the watch command and the
tests play them."""

from collections.abc import Callable

from core.play_episode import playEpisode
from core.policy import Policy
from rl.env import WhitechapelEnv
from rl.played_game import PlayedGame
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
    played = playEpisode(env, {Side.jack: jack, Side.police: police}, seed, onTurn)
    end = env.infos[Side.jack]
    return PlayedGame(played.actions, played.rewards, end["outcome"], end["winner"])
