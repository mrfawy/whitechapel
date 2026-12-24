"""Whitechapel's own probes (doc/telemetry.md, "Probes"), registered as this
package imports them: the env package names it in the "whitechapel.probes"
entry points. They need no torch: a network is asked only through the
context's player (`Policy.auxiliary`).

    jack_spot.py      JackSpot: how well the police's belief, and their network's head, locate Jack
    spot_scores.py    SpotScores: a distribution's rank, spread and one-of-N for Jack's spot
    shaper_moves.py   ShaperMoves: how much each shaper's potential moves a decision of its side
    shaper_tally.py   ShaperTally: the potentials' moves, gathered over a trace
"""

from whitechapel.env.rl.probes.jack_spot import JackSpot
from whitechapel.env.rl.probes.shaper_moves import ShaperMoves

__all__ = ["JackSpot", "ShaperMoves"]
