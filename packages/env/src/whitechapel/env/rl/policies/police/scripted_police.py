import random
from abc import abstractmethod

from whitechapel.core.scripted_policy import ScriptedPolicy
from whitechapel.env.rl.police_action_kind import PoliceActionKind
from whitechapel.env.rl.policies.game_view import GameView
from whitechapel.env.rl.side import Side


class ScriptedPolice(ScriptedPolicy[GameView]):
    """Scripted police: the legal actions in random order (random among equals),
    then the officer's move (`move`) or, once the officers have moved, the
    search or arrest (`clue`)."""

    def __init__(self, side: Side = Side.police):
        super().__init__(side)

    def act(self, env: GameView, rng: random.Random) -> int:
        legal = env.legalActions()
        rng.shuffle(legal)  # random among equals
        byKind = actionsByKind(env, legal)
        if byKind[PoliceActionKind.move]:
            return self.move(env, byKind[PoliceActionKind.move])
        return self.clue(env, byKind, legal)

    @abstractmethod
    def move(self, env: GameView, moves: list[int]) -> int:
        """The active officer's move, one of `moves`."""

    @abstractmethod
    def clue(self, env: GameView, byKind: dict[PoliceActionKind, list[int]], legal: list[int]) -> int:
        """The active officer's search or arrest, one of `legal` (`byKind` sorts them)."""


def actionsByKind(env: GameView, legal: list[int]) -> dict[PoliceActionKind, list[int]]:
    """The legal actions by kind, each in `legal`'s order."""
    byKind: dict[PoliceActionKind, list[int]] = {kind: [] for kind in PoliceActionKind}
    for action in legal:
        byKind[env.encoding.police.kind(action)].append(action)
    return byKind
