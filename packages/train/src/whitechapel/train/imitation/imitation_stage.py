from dataclasses import dataclass, replace

from whitechapel.core.side import Side
from whitechapel.train.imports import importName


@dataclass(frozen=True)
class ImitationStage:
    """A warm-up stage that copies a sensible bot or an imported network
    (doc/rl-review.md R6.6), as AlphaStar's agents start from a network trained
    on human games: a new network learns the `teacher`'s moves from its games
    against the other side's `opponents` (in turn), and its critic learns those
    games' returns. It passes once the network wins `passShare` of what the
    teacher wins against the same opponents.

    decisions: the teacher's decisions recorded; keep: the share of them
    recorded (the police make ~200 a game, each much like the last, and their
    observations are large); epochs: passes over the recording; evalGames:
    games against each opponent, for the network and for the teacher."""

    name: str
    teacher: str
    opponents: tuple[str, ...]
    decisions: int
    keep: float = 1.0
    epochs: int = 8
    evalGames: int = 100
    passShare: float = 0.8

    def withImports(self, side: Side, imports: dict[Side, list[str]]) -> "ImitationStage":
        """The stage for a league with imports: the side's import (an earlier
        league's best main, which started from the bot and improved on it) is
        the teacher instead of the bot, and the other side's imports join the
        opponents. Without an import of the side, the bot stays the teacher. A
        side has at most one teacher: copying two would blend their moves into a
        play that switches plans mid-game."""
        own, opponents = imports.get(side, []), self.opponents + tuple(imports.get(side.opponent, []))
        if len(own) > 1:
            raise ValueError(f"one {side.value} import can be the teacher, not {len(own)}: {', '.join(own)}")
        if not own:
            return replace(self, opponents=opponents)
        return replace(self, name=f"imitate-{importName(own[0])}", teacher=own[0], opponents=opponents)
