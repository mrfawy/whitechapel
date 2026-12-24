import argparse
from dataclasses import replace

from whitechapel.core.reward_options import SHAPER
from whitechapel.train.reward_tables import rewardKeysOf
from whitechapel.train.selection.selector import Selector
from whitechapel.train.selection.selector_registry import SELECTORS
from whitechapel.train.train_config import TrainConfig


@SELECTORS.register("shaper")
class ShaperSelector(Selector):
    """Which of the trained side's reward shapers teaches it best: it varies
    `[<side>.rewards] shaper`, each value a shaper's name and its label. A
    candidate's rewards are the game's for the side with the shared run's
    reward keys (gamma) and its shaper (`Game.rewardsFor`, which refuses a
    shaper the side has none of when the config loads). No preparation."""

    def variedKey(self) -> str:
        return f"[{self.shared.side.value}.rewards] {SHAPER}"

    def isVariedSet(self, args: argparse.Namespace) -> bool:
        return SHAPER in rewardKeysOf(self.game, args, self.shared.side)

    def valueOf(self, args: argparse.Namespace, text: str) -> str:
        return text

    def labelOf(self, value: str) -> str:
        return value

    def runWith(self, args: argparse.Namespace, value: str) -> TrainConfig:
        keys = rewardKeysOf(self.game, args, self.shared.side) | {SHAPER: value}
        return replace(self.shared, rewards=self.game.rewardsFor(self.shared.side, keys))
