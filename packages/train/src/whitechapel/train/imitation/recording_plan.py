from dataclasses import dataclass

from whitechapel.core.population import Population


@dataclass(frozen=True)
class RecordingPlan:
    """Whose games a recording plays and who labels them (doc/imitation-learning.md).

    `player` plays the population's seats in turn (game g's seat: its g-th, in
    turn), against each of `opponents` in turn (on seed `seed + g`); at each of
    its decisions, kept with probability `keep`,
    `teacher` says what it would do, and that is the label. With the teacher as
    the player (behavioural cloning) its own moves are the labels; with the
    network being trained as the player (DAgger's later rounds) the labels are
    the teacher's answers on the network's own positions. Each decision's
    return follows from the rewards of the game played, discounted by `gamma`.
    The specs are policy specs (agents.makePolicy): a registered name or a checkpoint."""

    population: Population
    teacher: str
    player: str
    opponents: tuple[str, ...]
    keep: float
    gamma: float
    seed: int

    @property
    def teacherPlays(self) -> bool:
        return self.player == self.teacher
