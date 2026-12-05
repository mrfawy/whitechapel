from pathlib import Path
from typing import Protocol

from agents.networks import NetworkSpec
from rl.side import Side
from training.imitation.imitation_result import ImitationResult
from training.imitation.imitation_stage import ImitationStage


class Imitator(Protocol):
    """What trains a curriculum's imitation stage: training.imitation.imitate.run,
    or a stand-in in tests. It saves the new network (a checkpoint) at `out`."""

    def __call__(
        self, stage: ImitationStage, side: Side, network: NetworkSpec, seed: int, out: Path, /
    ) -> ImitationResult: ...
