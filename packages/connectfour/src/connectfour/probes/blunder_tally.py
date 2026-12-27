from dataclasses import dataclass

import numpy as np

from connectfour.column_forks import allowsAFork, forks
from connectfour.column_threats import GIVES_A_WIN, OTHER_WIN, OWN_WIN, columnThreats, unforcedColumns

WIN_CHANCES, MISSED_WINS = "win-chances", "missed-wins"
BLOCK_CHANCES, MISSED_BLOCKS = "block-chances", "missed-blocks"
SAFE_CHANCES, GIVEN_WINS = "safe-chances", "given-wins"
FORK_CHANCES, MISSED_FORKS = "fork-chances", "missed-forks"
GUARD_CHANCES, ALLOWED_FORKS = "guard-chances", "allowed-forks"
FORKS_FACED = "forks-faced"


@dataclass
class BlunderTally:
    """One player's decisions, judged from the mover's board one and two moves
    ahead (column_threats.py, column_forks.py). A decision is the first that
    applies of: a win it could take; a fork it faces (the other has two wins:
    lost, whatever it plays); a single win of the other's to block; else a quiet
    move, where it may hand over a win when it had a drop that hands over none,
    miss a fork it could make, or allow the other one when it had a safe drop
    that allows none."""

    decisions: int = 0
    winChances: int = 0
    missedWins: int = 0
    forksFaced: int = 0
    blockChances: int = 0
    missedBlocks: int = 0
    safeChances: int = 0
    givenWins: int = 0
    forkChances: int = 0
    missedForks: int = 0
    guardChances: int = 0
    allowedForks: int = 0

    def see(self, board: np.ndarray, legal: list[int], action: int) -> None:
        """Count one decision: the mover's board, its legal columns and the column it played."""
        self.decisions += 1
        threats = columnThreats(board)
        if threats[OWN_WIN].any():
            self.winChances += 1
            self.missedWins += not threats[OWN_WIN, action]
        elif threats[OTHER_WIN].sum() > 1:
            self.forksFaced += 1
        elif threats[OTHER_WIN].any():
            self.blockChances += 1
            self.missedBlocks += not threats[OTHER_WIN, action]
        else:
            self.seeQuiet(board, unforcedColumns(threats, legal), action, givesAWin=bool(threats[GIVES_A_WIN, action]))

    def seeQuiet(self, board: np.ndarray, safe: list[int], action: int, *, givesAWin: bool) -> None:
        """Count a quiet move: `safe` the drops that hand over no win."""
        if not safe:
            return
        self.safeChances += 1
        self.givenWins += givesAWin
        forking = [column for column in safe if forks(board, column)]
        if forking:
            self.forkChances += 1
            self.missedForks += action not in forking
            return
        guarded = [column for column in safe if not allowsAFork(board, column)]
        if guarded:
            self.guardChances += 1
            self.allowedForks += action not in guarded

    def counts(self) -> dict[str, int]:
        """Its chances and blunders, by name."""
        return {
            "decisions": self.decisions,
            WIN_CHANCES: self.winChances,
            MISSED_WINS: self.missedWins,
            FORKS_FACED: self.forksFaced,
            BLOCK_CHANCES: self.blockChances,
            MISSED_BLOCKS: self.missedBlocks,
            SAFE_CHANCES: self.safeChances,
            GIVEN_WINS: self.givenWins,
            FORK_CHANCES: self.forkChances,
            MISSED_FORKS: self.missedForks,
            GUARD_CHANCES: self.guardChances,
            ALLOWED_FORKS: self.allowedForks,
        }
