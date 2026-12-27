"""Connect Four's own probes, registered as this package imports them: the
connectfour package names it in the "thoth.probes" entry points. They need
no torch: a decision is judged from the board alone.

    blunder_tally.py     BlunderTally: one player's chances and blunders, one move ahead
    blunders.py          Blunders: missed wins, missed blocks and drops under the other's win, per player
    blunders_result.py   BlundersResult: its answer
"""

from connectfour.probes.blunders import Blunders

__all__ = ["Blunders"]
