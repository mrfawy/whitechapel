from typing import Protocol

from whitechapel.core.turn_based_env import TurnBasedEnv


class GameObserver(Protocol):
    """What a probe watches in one of its games (ProbeGame): each of its
    player's decisions, before the player moves, and every step of the game,
    after it (the env then holds what the step paid, and whether it ended a
    stretch of play or the game)."""

    def decide(self, env: TurnBasedEnv) -> None: ...

    def stepped(self, env: TurnBasedEnv) -> None: ...
