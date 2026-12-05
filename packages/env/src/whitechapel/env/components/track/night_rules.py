from dataclasses import dataclass


@dataclass(frozen=True)
class NightRules:
    """What one night gives Jack: his coach and alley tokens (rulebook pp. 19-20),
    and on night 3 the double event (two murders, the police act first, p. 21)."""

    coachMoves: int
    alleyMoves: int
    doubleEvent: bool = False
