from dataclasses import dataclass

from thoth.core.representation_names import RepresentationNames
from thoth.core.reward_settings import RewardSettings
from thoth.core.side import Side


@dataclass(frozen=True)
class RecordingPlan:
    """Whose games a recording plays and who labels them.

    `player` plays `side` against each of `opponents` in turn (game g on seed
    `seed + g`); at each of the side's decisions, kept with probability `keep`,
    `teacher` says what it would do, and that is the label. With the teacher as
    the player (behavioural cloning) its own moves are the labels; with the
    network being trained as the player (DAgger's later rounds) the labels are
    the teacher's answers on the network's own positions. Each decision's
    return follows from the game's rewards (`rewards`; None: the game's
    defaults), discounted by the side's gamma there. The specs are policy
    specs (agents.makePolicy): a registered name or a checkpoint. Each kept
    decision is recorded as the network being trained sees it, through its
    `representations`, and so is its label: the choice that plays the
    teacher's move."""

    side: Side
    teacher: str
    player: str
    opponents: tuple[str, ...]
    keep: float
    seed: int
    rewards: RewardSettings | None = None
    representations: RepresentationNames = RepresentationNames()  # what the network being trained reads

    @property
    def teacherPlays(self) -> bool:
        return self.player == self.teacher
